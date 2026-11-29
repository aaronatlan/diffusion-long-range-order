import numpy as np
import pytest

from lro import detect as D
from lro import patterns as P
from lro import render as R

SIZE = 128
A = 6.0


def _run(family, noise=0.0, n=8, seed=0):
    """Recall on points away from the border, precision against all true points, mean error."""
    rng = np.random.default_rng(seed)
    rec, prec, err = [], [], []
    for _ in range(n):
        pts = P.sample(family, rng, SIZE / A) * A            # px
        img = R.render(pts / A, SIZE)
        if noise:
            img = np.clip(img + noise * rng.standard_normal(img.shape), 0, 1)
        det = D.detect(img)
        # precision: every detection must correspond to a true blob (margin points included)
        _, fi = D.match(pts, det.points, 1.0)
        prec.append(len(fi) / len(det.points))
        # recall: blobs whose centre is at least 1.5 px from the border must all be found
        inner = pts[np.all((pts >= 1.5) & (pts < SIZE - 1.5), axis=1)]
        ti, fi2 = D.match(inner, det.points, 1.0)
        rec.append(len(ti) / len(inner))
        err.append(np.linalg.norm(inner[ti] - det.points[fi2], axis=1).mean())
    return np.mean(rec), np.mean(prec), np.mean(err)


@pytest.mark.parametrize("family", ["TF", "TR", "FIB", "PEN", "RSA"])
def test_clean_roundtrip(family):
    rec, prec, err = _run(family)
    assert rec >= 0.99 and prec >= 0.99
    assert err < 0.2                                          # sub-pixel accuracy (px)


@pytest.mark.parametrize("family", ["TF", "PEN"])
def test_noisy_roundtrip(family):
    # pixel noise of std 0.1 (a tenth of a blob's height): still almost every blob, error < 0.2 px
    rec, prec, err = _run(family, noise=0.1)
    assert rec >= 0.99 and prec >= 0.99
    assert err < 0.2


def test_isolated_blob_is_exact():
    pt = np.array([[37.3, 52.8]])                            # px, arbitrary sub-pixel position
    det = D.detect(R.render(pt / A, SIZE))
    assert len(det.points) == 1
    assert np.linalg.norm(det.points[0] - pt[0]) < 1e-3
    assert det.heights[0] == pytest.approx(1.0, abs=0.05)


def test_match_is_one_to_one():
    t = np.array([[0.0, 0.0], [1.0, 0.0]])
    f = np.array([[0.1, 0.0]])
    ti, fi = D.match(t, f, tol=0.5)
    assert list(ti) == [0] and list(fi) == [0]

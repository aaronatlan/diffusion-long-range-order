import numpy as np
import pytest

from lro import patterns as P
from lro import render as R


@pytest.mark.parametrize("size", [64, 128])
def test_single_blob(size):
    # a point at the centre of pixel (row 10, column 20) gives a peak of 1 exactly there
    a = 6.0
    pt = np.array([[20.5 / a, 10.5 / a]])
    img = R.render(pt, size)
    assert img.shape == (size, size)
    assert np.unravel_index(np.argmax(img), img.shape) == (10, 20)
    assert img[10, 20] == pytest.approx(1.0)
    # isolated blob: total mass = 2 pi sigma^2 (sigma = 1 px)
    assert img.sum() == pytest.approx(2 * np.pi, rel=1e-3)
    # separable Gaussian: value one pixel away is exp(-1/2)
    assert img[10, 21] == pytest.approx(np.exp(-0.5), rel=1e-6)


def test_size_agnostic():
    # the same points rendered at 64 and 128: the 64 image is the top-left corner of the 128 one
    pts = P.sample("PEN", np.random.default_rng(0), 128 / 6)
    big, small = R.render(pts, 128), R.render(pts, 64)
    assert np.array_equal(big[:64, :64], small)


def test_ordered_blobs_do_not_saturate():
    # ordered families: neighbours are far enough apart that almost no pixel is clipped
    rng = np.random.default_rng(1)
    for f in ("TF", "TR", "FIB", "PEN", "RSA"):
        img = R.render(P.sample(f, rng, 128 / 6), 128)
        assert (img >= 0.999).mean() < 0.002


def test_uint8_and_model_range():
    img = R.render(P.sample("TF", np.random.default_rng(0), 64 / 6), 64)
    back = R.from_uint8(R.to_uint8(img))
    assert np.abs(back - img).max() <= 0.5 / 255 + 1e-7
    x = R.to_model(img)
    assert x.min() >= -1 and x.max() <= 1
    assert np.allclose(R.from_model(x), img, atol=1e-6)


def test_gaussian_field_matches_second_order_statistics():
    rng = np.random.default_rng(0)
    imgs = np.stack([R.render(P.sample("TR", rng, 64 / 6), 64) for _ in range(256)])
    Pw, mean, std = R.power_spectrum(imgs)
    g = R.gaussian_field(rng, Pw, mean, 512)
    assert g.mean() == pytest.approx(mean, abs=0.01)
    assert g.std() == pytest.approx(std, rel=0.03)
    # same spectrum, compared ring by ring (radial bins of |q|)
    Pg, _, _ = R.power_spectrum(g)
    q = np.hypot(*np.meshgrid(np.fft.fftfreq(64), np.fft.fftfreq(64)))
    bins = np.digitize(q, np.linspace(0.02, 0.5, 16))
    a = np.array([Pw[bins == k].mean() for k in range(1, 16)])
    b = np.array([Pg[bins == k].mean() for k in range(1, 16)])
    assert np.all(np.abs(b / a - 1) < 0.1)

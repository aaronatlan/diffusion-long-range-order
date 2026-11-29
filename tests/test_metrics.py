import numpy as np
import pytest

from lro import fourier as F
from lro import metrics as M
from lro import patterns as P

SIZE, A, N = 128, 6.0, 8


def _prof(gen, family, seed):
    rng = np.random.default_rng(seed)
    return M.profile_from_points([gen(rng) * A for _ in range(N)], SIZE, family)


@pytest.fixture(scope="module")
def refs():
    out = {}
    for fam in ("TF", "TR"):
        out[fam] = (_prof(lambda r: P.sample(fam, r, SIZE / A), fam, 1),
                    _prof(lambda r: P.sample("RSA", r, SIZE / A), fam, 2))
    return out


def test_window_coherence_is_one_on_a_perfect_crystal():
    rng = np.random.default_rng(0)
    pts = P.sample("TR", rng, SIZE / A) * A
    L = 32
    inside = np.all((pts >= 0) & (pts < L), axis=1)
    c = M.window_coherence(pts[inside], M.K0_PER_A["TR"] / A, M.BAND, L)
    assert c == pytest.approx(1.0, abs=1e-3)       # orientation found by the max over the band


def test_crossing_interpolation():
    ws = (10, 20, 40)
    xi, above = M.crossing(ws, np.array([0.9, 0.7, 0.3]))
    assert not above and 20 < xi < 40
    assert M.crossing(ws, np.array([0.9, 0.8, 0.6])) == (40.0, True)


@pytest.mark.parametrize("fam", ["TF", "TR"])
def test_references_and_controls(refs, fam):
    perf, rsa = refs[fam]
    # perfect patterns: censored from above; RSA: censored from below
    res = M.coherence_length(_prof(lambda r: P.sample(fam, r, SIZE / A), fam, 3), perf, rsa, n_boot=50)
    assert res.censored == "above"
    res = M.coherence_length(_prof(lambda r: P.sample("RSA", r, SIZE / A), fam, 4), perf, rsa, n_boot=50)
    assert res.censored == "below"


def test_small_jitter_keeps_order(refs):
    perf, rsa = refs["TR"]

    def jittered(r):
        p = P.sample("TR", r, SIZE / A)
        return p + 0.05 * r.standard_normal(p.shape)

    assert M.coherence_length(_prof(jittered, "TR", 5), perf, rsa, n_boot=50).censored == "above"


def test_xi_increases_with_domain_size(refs):
    perf, rsa = refs["TR"]
    xis = [M.coherence_length(_prof(lambda r, D=D: P.mosaic("TR", r, SIZE / A, D), "TR", 6 + D),
                              perf, rsa, n_boot=20).xi for D in (3, 5, 8)]
    assert xis[0] < xis[1] < xis[2]


# --- local-precision guard (DECISIONS 2026-11-27) ---------------------------------------------


@pytest.mark.parametrize("sigma", [0.0, 0.05, 0.1])
def test_s_raw_tracks_jitter_on_triangular_lattice(sigma):
    rng = np.random.default_rng(10)
    res = []
    for _ in range(4):
        p = P.sample("TR", rng, SIZE / A)
        res.append(M.mode_residuals((p + sigma * rng.standard_normal(p.shape)) * A, SIZE, "TR"))
    assert M.s_raw(np.concatenate(res)) == pytest.approx(sigma, abs=0.012)


def test_domain_walls_are_not_imprecision():
    rng = np.random.default_rng(11)
    res = np.concatenate([M.mode_residuals(P.mosaic("PEN", rng, SIZE / A, 4) * A, SIZE, "PEN")
                          for _ in range(4)])
    assert M.s_raw(res) < 0.025          # median: wall pairs do not inflate it


def test_sigma_from_curve_inverts_and_censors():
    cs, ss = [0.0, 0.05, 0.1], [0.01, 0.05, 0.08]
    assert M.sigma_from_curve(0.065, cs, ss) == (pytest.approx(0.075), "")
    assert M.sigma_from_curve(0.0, cs, ss)[1] == "below"
    assert M.sigma_from_curve(0.2, cs, ss)[1] == "above"


def test_calibration_round_trip_and_refusal(tmp_path, refs):
    perf, rsa = refs["TR"]
    M.save_calibration("TR", SIZE, perf, rsa, {"curve_sigma_a": [0, 0.05], "curve_s_raw": [0, 0.05],
                                                "s_raw_threshold": 0.05}, out_dir=tmp_path)
    p2, r2, meta = M.load_calibration("TR", SIZE, in_dir=tmp_path)
    assert np.allclose(p2.mean(), perf.mean()) and meta["metric_version"] == M.METRIC_VERSION
    with pytest.raises(FileNotFoundError):
        M.load_calibration("PEN", SIZE, in_dir=tmp_path)


def test_higher_threshold_gives_a_shorter_xi():
    ws = (24, 32, 48, 64, 96, 128)
    r = np.array([0.97, 0.93, 0.85, 0.72, 0.55, 0.40])
    xi_half, _ = M.crossing(ws, r, M.HALF)
    xi_high, _ = M.crossing(ws, r, M.HIGH)
    assert 32 < xi_high < 64 < 96 < xi_half < 128
    assert M.levels_for("TR") == (0.5, 0.8) and M.levels_for("PEN") == (0.5,)

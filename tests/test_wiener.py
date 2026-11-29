"""The Wiener denoiser is the optimal linear one: checked on a Gaussian field with known spectrum."""
import numpy as np
import pytest
import torch

from lro import objectives as O
from lro import render as R
from lro import samplers as SA
from lro.models import rf
from lro.wiener import Wiener, spectrum

S = 32


@pytest.fixture(scope="module")
def field():
    """A stationary Gaussian field with a ring-shaped spectrum (like TR), mean 0.2."""
    q = np.fft.fftfreq(S)
    Q = np.hypot(*np.meshgrid(q, q, indexing="ij"))
    P = 0.02 + 2.0 * np.exp(-((Q - 0.15) / 0.03) ** 2)
    x = R.gaussian_field(np.random.default_rng(0), P, 0.2, 2000)
    return P, x


def test_spectrum_estimate(field):
    P, x = field
    P_hat, mean = spectrum(x)
    assert mean == pytest.approx(0.2, abs=0.01)
    assert np.allclose(P_hat, P, rtol=0.15, atol=0.01)


@pytest.mark.parametrize("snr", [0.3, 3.0])
def test_wiener_beats_other_linear_filters(field, snr):
    P, x = field
    obj = O.make("fm")
    w = Wiener(P, 0.2, obj)
    t = O.t_fm_of_snr(snr)
    x0 = torch.from_numpy(x[:500])[:, None]
    xt = (1 - t) * torch.randn(x0.shape, generator=torch.Generator().manual_seed(1)) + t * x0
    s = torch.full((500,), t)
    mse = lambda est: float(((est - x0) ** 2).mean())
    best = mse(w.x0hat(xt, s))
    # theory: mean over modes of sigma^2 P / (alpha^2 P + sigma^2)
    theory = float(np.mean((1 - t) ** 2 * P / (t * t * P + (1 - t) ** 2)))
    assert best == pytest.approx(theory, rel=0.05)
    for scale in (0.8, 1.25):                       # any other filter is worse
        w2 = Wiener(P * scale, 0.2, obj)
        assert mse(w2.x0hat(xt, s)) > best


@pytest.mark.parametrize("objective,sampler,steps", [("fm", "heun", 50), ("ddpm", "ancestral", 250)])
def test_wiener_sampler_reproduces_the_gaussian_field(field, objective, sampler, steps):
    P, _ = field
    obj = O.make(objective)
    x = SA.sample(Wiener(P, 0.2, obj), obj, 400, S, sampler, steps, seed=2, batch=400, clip=False)
    P_s, mean = spectrum(x[:, 0].numpy())
    assert mean == pytest.approx(0.2, abs=0.02)
    ring = P > 1.0
    assert P_s[ring].mean() == pytest.approx(P[ring].mean(), rel=0.1)
    assert P_s[~ring].mean() == pytest.approx(P[~ring].mean(), rel=0.2)


def test_wiener_kernel_width_shrinks_as_noise_drops(field):
    P, _ = field
    obj = O.make("fm")
    w = Wiener(P, 0.2, obj)
    x0 = torch.zeros(1, 1, S, S, dtype=torch.float32)
    widths = [rf.effective_width(rf.mean_abs_jacobian(w, obj, x0, snr), 0.9) for snr in (0.1, 100.0)]
    assert widths[1] <= widths[0]

"""Objectives and samplers, checked on Gaussian data where the optimal denoiser is exact.

Data: every pixel i.i.d. N(M, S^2), with M +- 3.5 S inside [-1, 1] (the DDPM sampler clips
x0_hat to the data range [-1, 1]). For x_t = alpha x0 + sigma eps, the posterior mean is
    E[x0 | x_t] = M + alpha S^2 / (alpha^2 S^2 + sigma^2) (x_t - alpha M).
An "oracle network" returning the corresponding eps / x0 / v makes every sampler an exact
sampler up to discretization: the samples must have mean M and std S.
"""
import math

import pytest
import torch

from lro import objectives as O
from lro import samplers as SA
from lro.models.hardrf import HardRF

M, S = 0.3, 0.2


def post_mean(xt, a, s):
    return M + a * S ** 2 / (a ** 2 * S ** 2 + s ** 2) * (xt - a * M)


def oracle(obj):
    def net(xt, s_in):
        if isinstance(obj, O.FlowMatching):
            t = s_in[:, None, None, None]
            x0 = post_mean(xt, t, 1 - t)
            z = (xt - t * x0) / (1 - t)
            return x0 - z
        tt = (s_in * obj.T).round().long()
        a, s = (c[:, None, None, None] for c in obj.coeffs(tt))
        x0 = post_mean(xt, a, s)
        return (xt - a * x0) / s if obj.pred == "eps" else x0
    return net


# relative tolerance on the std = discretization error at the step counts we use (measured:
# FM heun 50 +0.3 %, euler 200 -1 %, DDPM ancestral 250 -3.7 %, DDIM 50 -6 %; it vanishes as the
# number of steps grows, see the convergence test below)
@pytest.mark.parametrize("objective,pred,sampler,steps,tol", [
    ("fm", "v", "heun", 50, 0.03), ("fm", "v", "euler", 200, 0.03),
    ("ddpm", "eps", "ancestral", 250, 0.05), ("ddpm", "eps", "ddim", 50, 0.08),
    ("ddpm", "x0", "ancestral", 250, 0.05),
])
def test_exact_denoiser_reproduces_the_data_distribution(objective, pred, sampler, steps, tol):
    obj = O.make(objective, pred)
    x = SA.sample(oracle(obj), obj, n=1000, size=8, sampler=sampler, steps=steps, seed=1, batch=1000)
    assert x.mean().item() == pytest.approx(M, abs=0.01)
    assert x.std().item() == pytest.approx(S, rel=tol)


@pytest.mark.parametrize("sampler,few,many", [("ancestral", 50, 1000), ("ddim", 20, 250),
                                              ("euler", 20, 400)])
def test_discretization_error_shrinks_with_more_steps(sampler, few, many):
    obj = O.make("fm" if sampler == "euler" else "ddpm")
    err = [abs(SA.sample(oracle(obj), obj, 1000, 8, sampler, k, seed=1, batch=1000).std().item() - S)
           for k in (few, many)]
    assert err[1] < err[0] and err[1] < 0.02 * S


def test_cosine_schedule():
    d = O.DDPM()
    assert d.abar[0] == 1 and d.abar[-1] < 1e-4
    assert torch.all(d.abar[1:] < d.abar[:-1]) and d.beta.max() <= 0.999
    assert SA.ddpm_steps(1000, 250)[0] == 1000 and SA.ddpm_steps(1000, 250)[-1] == 0
    assert len(SA.ddpm_steps(1000, 250)) == 251


def test_equal_snr_conversions():
    for snr in (0.01, 1.0, 100.0):
        t = O.t_fm_of_snr(snr)
        assert t ** 2 / (1 - t) ** 2 == pytest.approx(snr)
        ab = O.abar_of_snr(snr)
        assert ab / (1 - ab) == pytest.approx(snr)


def test_fm_target_points_to_the_data():
    x0, z, t = torch.randn(3, 1, 8, 8), torch.randn(3, 1, 8, 8), torch.rand(3)
    tt = t[:, None, None, None]
    xt = (1 - tt) * z + tt * x0
    assert torch.allclose(O.FlowMatching.x0_from_v(x0 - z, xt, t), x0, atol=1e-6)


@pytest.mark.parametrize("objective", ["fm", "ddpm"])
def test_loss_backpropagates_through_the_model(objective):
    torch.manual_seed(0)
    net, obj = HardRF(1, width=8, depth=2), O.make(objective)
    loss = obj.loss(net, torch.rand(2, 1, 16, 16) * 2 - 1)
    loss.backward()
    assert math.isfinite(loss.item()) and net.head.weight.grad.abs().sum() > 0


def test_sampling_is_reproducible():
    obj = O.make("ddpm")
    a = SA.sample(oracle(obj), obj, 4, 8, "ancestral", 20, seed=3)
    b = SA.sample(oracle(obj), obj, 4, 8, "ancestral", 20, seed=3)
    assert torch.equal(a, b)


def test_why_ddpm_needs_clipping():
    """At t = T, x0_hat = (x_t - sqrt(1 - abar) eps_hat) / sqrt(abar) with sqrt(abar_T) ~ 5e-5:
    an error of 0.01 on eps_hat becomes an error of ~200 on x0_hat (the smoke test of 2026-11-28
    diverged this way). The sampler clips x0_hat to [-1, 1]."""
    obj = O.make("ddpm")
    t = torch.full((1,), obj.T, dtype=torch.long)
    xt = torch.randn(1, 1, 8, 8)
    _, x0_exact = obj.eps_x0(oracle(obj)(xt, obj.s_of(t)), xt, t)
    _, x0_off = obj.eps_x0(oracle(obj)(xt, obj.s_of(t)) + 0.01, xt, t)
    assert (x0_off - x0_exact).abs().min() > 100

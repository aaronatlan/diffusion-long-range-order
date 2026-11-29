"""Wiener denoiser: the optimal *linear* denoiser, the exact prediction of the "linear data"
hypothesis (PLAN, analysis 3).

Setting. Training images are a stationary random field (random translations, patterns.py): its
mean mu is constant and its covariance depends only on the shift, k(r, r') = k(r - r'). Such a
covariance is diagonal in Fourier space, with eigenvalues the power spectrum P(q)
(render.power_spectrum, normalized as |FFT|^2 / N_pix, periodic boundary).

The denoiser. Observe x_t = alpha x0 + sigma eps (eps white, spectrum 1). Among all estimators of
x0 that are *linear* in x_t, the one with the smallest mean squared error is, mode by mode,
    x0_hat = mu + IFFT[ H(q) * FFT(x_t - alpha mu) ],     H(q) = alpha P(q) / (alpha^2 P(q) + sigma^2).
(Ridge regression in the Fourier basis, ML lec 4-5: each Fourier mode is an independent scalar
problem "x_t(q) = alpha x0(q) + noise", whose best linear estimate shrinks x_t(q) by the ratio of
signal to signal + noise.) If the data were Gaussian with this spectrum, it would be the exact
posterior mean E[x0 | x_t] (Gaussian conditioning, ML lec 19), hence the optimal denoiser at all.
For our point patterns it is only the best denoiser that uses second-order statistics: what
Lukoianov et al. argue a trained network effectively learns.

What it is used for
-------------------
1. Wiener sampler: plug it into the same samplers as the networks (objectives' parametrization:
   v for flow matching, eps for DDPM). For Gaussian data it would sample exactly the Gaussian field
   with spectrum P (the GRF control, render.gaussian_field). Its samples are the prediction of the
   linear hypothesis: compare their xi with the networks'.
2. Wiener kernel and R_W(SNR): the Jacobian of x0_hat is the convolution kernel IFFT[H]; its
   effective width (models/rf.py) is R_W, to compare with the networks' R_eff. It depends only on
   the SNR (H = SNR P / (SNR P + 1) / alpha, and the width ignores the scale).
3. Gap between a network and Wiener at equal SNR: mean squared difference of their x0_hat.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from . import objectives as O


def spectrum(images_model: np.ndarray) -> tuple[np.ndarray, float]:
    """(P, mean) of images in the model range [-1, 1] (shape (n, S, S))."""
    from .render import power_spectrum

    P, mean, _ = power_spectrum(images_model)
    return P, mean


class Wiener(nn.Module):
    """Behaves like a trained network net(x_t, s) for the given objective."""

    def __init__(self, P: np.ndarray, mean: float, obj):
        super().__init__()
        self.register_buffer("P", torch.as_tensor(P, dtype=torch.float32))
        self.mean = float(mean)
        self.obj = obj

    def coeffs(self, s: torch.Tensor):
        if isinstance(self.obj, O.FlowMatching):
            return self.obj.coeffs(s)
        t = (s * self.obj.T).round().long()
        return self.obj.coeffs(t)

    def x0hat(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        a, sg = (c.to(x.dtype)[:, None, None] for c in self.coeffs(s))
        P = self.P.to(x.dtype)[None]
        H = a * P / (a * a * P + sg * sg)
        X = torch.fft.fft2(x[:, 0] - a * self.mean)
        return (self.mean + torch.fft.ifft2(H * X).real)[:, None]

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        x0 = self.x0hat(x, s)
        a, sg = (c.to(x.dtype)[:, None, None, None] for c in self.coeffs(s))
        if isinstance(self.obj, O.FlowMatching):
            return (x0 - x) / sg                         # v, from x0_hat = x_t + (1 - t) v
        return (x - a * x0) / sg if self.obj.pred == "eps" else x0


@torch.no_grad()
def gap_to_network(net, obj, wiener: Wiener, x0: torch.Tensor, snrs, seed: int = 0) -> dict:
    """Network vs Wiener on the same noisy inputs, at each SNR. Two numbers, both relative to
    Wiener's own mean squared error E_W = mean (x0_hat_W - x0)^2:
      gap        mean (x0_hat_net - x0_hat_W)^2 / E_W   (0 = the network is the Wiener filter;
                 ~1 = it differs from Wiener as much as Wiener differs from the truth)
      mse_ratio  mean (x0_hat_net - x0)^2 / E_W         (< 1: the network denoises better than
                 the best linear denoiser, so it uses more than second-order statistics)"""
    from .models.rf import _noisy_and_x0hat

    out = {"gap": [], "mse_ratio": []}
    for i, snr in enumerate(snrs):
        gen = torch.Generator().manual_seed(seed + i)
        xt, f_net = _noisy_and_x0hat(net, obj, x0, snr, gen)
        gen = torch.Generator().manual_seed(seed + i)
        _, f_w = _noisy_and_x0hat(wiener, obj, x0, snr, gen)
        xt = xt.detach()
        a_net, a_w = f_net(xt), f_w(xt)
        x0 = x0.to(a_w.device)
        e_w = ((a_w - x0) ** 2).mean()
        out["gap"].append(float(((a_net - a_w) ** 2).mean() / e_w))
        out["mse_ratio"].append(float(((a_net - x0) ** 2).mean() / e_w))
    return out

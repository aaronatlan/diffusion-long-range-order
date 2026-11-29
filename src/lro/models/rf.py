"""Effective receptive field of a trained denoiser, from its Jacobian.

Theoretical vs effective. 6.7960 lec 4 defines the receptive field as "the input subset that can
influence a particular unit's activation". For the hard-RF CNN it is exactly R (models/hardrf.py),
for the U-Net it is the whole image. But "can influence" is not "does influence": a trained network
may put almost all its weight on a small neighbourhood (Kamb & Ganguli's claim for U-Nets).
The effective receptive field measures what the trained denoiser actually uses.

Definition (NOTATION). The denoiser is D(x_t) = x0_hat, the estimate of the clean image at noise
level SNR (obtained from the network output: objectives.py). For an output pixel p,
    J_p(q) = d x0_hat[p] / d x_t[q]          (one row of the Jacobian)
says how much input pixel q moves the output at p. We average |J_p(q)| over test images (held-out
data, noised at that SNR) and over a few output pixels p near the centre (2 x 2 block, so both
parities of the hard-RF CNN's pixel grid are included), shifting each map so that p is at the
centre. Then
    R_eff,f(SNR) = side of the smallest centred square (odd width 2 rho + 1) that contains a
                   fraction f of the L1 mass of the averaged |J|        (f = 0.9 by default).
It is a full width, like R. For the hard-RF CNN, J is exactly zero outside the window of side R,
which is aligned on the 2 x 2 grid and so extends R/2 or R/2 - 1 pixels on each side of p: the
centred square that contains it has width at most R + 1, hence R_eff,1.0 <= R + 1.

Why the Jacobian of x0_hat (not of the raw network output): x0_hat is the same object for DDPM
and flow matching (posterior-mean estimate of the clean image), so the two methods are compared at
equal SNR on the same quantity. For the optimal denoiser of Gaussian data, it is the Wiener filter
and its Jacobian is the Wiener kernel (wiener.py, R_W).

Computation. Images of a batch do not interact (no batch statistics in our models), so the
gradient of sum_b x0_hat[b, p] with respect to the batch gives every image's Jacobian row at once:
one backward pass per (SNR, output pixel).
"""

from __future__ import annotations

import numpy as np
import torch

from .. import objectives as O

FM_TIMES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)   # PLAN: t in {0.1 ... 0.9} (FM time)


def snr_grid() -> list[float]:
    """The SNR levels of the plan, defined by flow-matching times (SNR = t^2 / (1 - t)^2)."""
    return [t * t / (1 - t) ** 2 for t in FM_TIMES]


def _noisy_and_x0hat(net, obj, x0: torch.Tensor, snr: float, gen: torch.Generator):
    """x_t at the given SNR (requires grad) and a function x_t -> x0_hat for this objective."""
    B = x0.shape[0]
    noise = torch.randn(x0.shape, generator=gen).to(x0.device)
    if isinstance(obj, O.FlowMatching):
        t = O.t_fm_of_snr(snr)
        tt = torch.full((B,), t, device=x0.device)
        xt = (1 - t) * noise + t * x0

        def x0hat(x):
            return O.FlowMatching.x0_from_v(net(x, tt), x, tt)
    else:
        ab_target = O.abar_of_snr(snr)
        step = int(torch.argmin((obj.abar[1:] - ab_target).abs())) + 1   # nearest discrete step
        ts = torch.full((B,), step, dtype=torch.long, device=x0.device)
        a, s = obj.coeffs(ts)
        xt = a[:, None, None, None] * x0 + s[:, None, None, None] * noise

        def x0hat(x):
            return obj.eps_x0(net(x, obj.s_of(ts)), x, ts)[1]
    return xt.detach().requires_grad_(True), x0hat


def mean_abs_jacobian(net, obj, x0: torch.Tensor, snr: float, seed: int = 0) -> np.ndarray:
    """Average |J_p(.)| over the batch x0 (B, 1, S, S) and the 4 central output pixels, each map
    shifted so that its output pixel sits at (S // 2, S // 2). Returns an (S, S) array."""
    S = x0.shape[-1]
    c = S // 2
    gen = torch.Generator().manual_seed(seed)
    acc = np.zeros((S, S))
    for dy in (0, 1):
        for dx in (0, 1):
            xt, x0hat = _noisy_and_x0hat(net, obj, x0, snr, gen)
            py, px = c - 1 + dy, c - 1 + dx
            x0hat(xt)[:, 0, py, px].sum().backward()
            g = xt.grad[:, 0].abs().mean(0).cpu().double().numpy()      # float64 on the CPU (MPS)
            acc += np.roll(g, (c - py, c - px), axis=(0, 1))   # output pixel -> centre
    return acc / 4


def effective_width(jac: np.ndarray, frac: float = 0.9) -> int:
    """Side (odd, 2 rho + 1) of the smallest square centred at (S//2, S//2) holding ``frac`` of the
    L1 mass of ``jac``."""
    S = jac.shape[0]
    c = S // 2
    total = jac.sum()
    for rho in range(S):
        lo, hi = max(0, c - rho), min(S, c + rho + 1)
        if jac[lo:hi, lo:hi].sum() >= frac * total - 1e-12 * total:
            return 2 * rho + 1
    return S


def effective_rf(net, obj, x0: torch.Tensor, snrs=None, fracs=(0.5, 0.9), seed: int = 0) -> dict:
    """R_eff,f at every SNR level, plus the averaged |J| maps (for figures)."""
    snrs = snr_grid() if snrs is None else snrs
    net.eval()
    out = {"snr": list(snrs), "fm_t": [O.t_fm_of_snr(s) for s in snrs],
           **{f"R_eff_{int(100 * f)}": [] for f in fracs}, "maps": []}
    for i, snr in enumerate(snrs):
        jac = mean_abs_jacobian(net, obj, x0, snr, seed=seed + i)
        for f in fracs:
            out[f"R_eff_{int(100 * f)}"].append(effective_width(jac, f))
        out["maps"].append(jac.astype(np.float32))
    return out

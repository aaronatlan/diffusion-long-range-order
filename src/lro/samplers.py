"""Samplers: from a trained network to images (6.7960 lec 16, "Generation" and "Sampler designs").

Start from pure noise, evaluate the network, turn its prediction into a less noisy state, repeat.
Lec 16 lists the three design choices of a sampler: randomness (SDE vs ODE), time steps, and the
update rule. Ours:

Flow matching: deterministic ODE  d x_t / dt = v_theta(x_t, t),  from t = 0 (noise) to t = 1.
    euler  x_{t+h} = x_t + h v(x_t, t)                                  (lec 16)
    heun   predictor-corrector (improved Euler, order 2, beyond the course):
              x~ = x_t + h v(x_t, t);   x_{t+h} = x_t + h/2 [ v(x_t, t) + v(x~, t + h) ].
           The error per step is O(h^3) instead of O(h^2), so 50 Heun steps (99 network calls)
           are much more accurate than 99 Euler steps. Last step: plain Euler (the network is
           never evaluated at t = 1 exactly, where it was almost never trained).
    Uniform time grid t_i = i / N.

DDPM: K of the T = 1000 steps, evenly spaced (tau_K = T > ... > tau_1 >= 1, tau_0 = 0, abar_0 = 1),
the "respacing" of Nichol & Dhariwal: the schedule between two kept steps is
beta'_i = 1 - abar(tau_i) / abar(tau_{i-1}).
    ancestral  (stochastic, Ho et al. 2020, lec 16 "DDPM training and sampling"): sample the
               Gaussian posterior q(x_{tau_{i-1}} | x_{tau_i}, x0_hat):
               mean = sqrt(abar_p) beta' / (1 - abar) * x0_hat + sqrt(1 - beta') (1 - abar_p) / (1 - abar) * x,
               var  = (1 - abar_p) / (1 - abar) * beta'                   (no noise at the last step).
    ddim       (deterministic, eta = 0, Song et al. 2021): keep the predicted noise as it is,
               x_{tau_{i-1}} = sqrt(abar_p) x0_hat + sqrt(1 - abar_p) eps_hat.
    Clipping of x0_hat to [-1, 1] (the data range), then eps_hat recomputed from it, at every
    step (Ho et al. 2020; ``clip_denoised`` of Nichol & Dhariwal's code). Necessary: at t = T,
    sqrt(abar_T) ~ 5e-5 and x0_hat = (x_t - sqrt(1 - abar) eps_hat) / sqrt(abar) multiplies any
    error of eps_hat by ~2e4. Without clipping, the smoke test (TF, 3000 steps) gave pixels of
    ~27000 and samples of pure noise. Flow matching never divides by a small number (its x0_hat
    = x_t + (1 - t) v_hat), so it needs no clipping. Per pixel, so it does not break locality.

Reproducibility: the noise is drawn on the CPU with a seeded torch.Generator and moved to the
device, so the same seed gives the same starting noise on the Mac (MPS) and on the cluster (CUDA).
"""

from __future__ import annotations

import torch

from .objectives import DDPM, FlowMatching


def _randn(shape, gen: torch.Generator, device) -> torch.Tensor:
    return torch.randn(shape, generator=gen).to(device)


@torch.no_grad()
def sample(net, obj, n: int, size: int, sampler: str, steps: int, seed: int = 0,
           device: str | torch.device = "cpu", batch: int = 64, clip: bool = True) -> torch.Tensor:
    """n samples (n, 1, size, size), on the CPU, in the model range [-1, 1] (not clipped)."""
    gen = torch.Generator().manual_seed(seed)
    out = []
    for start in range(0, n, batch):
        b = min(batch, n - start)
        x = _randn((b, 1, size, size), gen, device)
        if isinstance(obj, FlowMatching):
            x = _fm(net, x, sampler, steps)
        elif isinstance(obj, DDPM):
            x = _ddpm(net, obj, x, sampler, steps, gen, clip)
        else:
            raise TypeError(type(obj))
        out.append(x.float().cpu())
    return torch.cat(out)


def _fm(net, x, sampler, N):
    if sampler not in ("euler", "heun"):
        raise ValueError(f"flow matching sampler {sampler!r}")
    h = 1.0 / N
    for i in range(N):
        t = torch.full((x.shape[0],), i * h, device=x.device)
        d = net(x, t)
        x_next = x + h * d
        if sampler == "heun" and i < N - 1:
            d2 = net(x_next, t + h)
            x_next = x + 0.5 * h * (d + d2)
        x = x_next
    return x


def ddpm_steps(T: int, K: int) -> list[int]:
    """K evenly spaced steps in [1, T], decreasing, followed by 0."""
    taus = torch.linspace(1, T, K).round().long().unique().tolist()
    return sorted(taus, reverse=True) + [0]


def _ddpm(net, obj: DDPM, x, sampler, K, gen, clip=True):
    if sampler not in ("ancestral", "ddim"):
        raise ValueError(f"DDPM sampler {sampler!r}")
    taus = ddpm_steps(obj.T, K)
    abar = obj.abar
    for t, tp in zip(taus[:-1], taus[1:]):
        tt = torch.full((x.shape[0],), t, device=x.device, dtype=torch.long)
        eps, x0 = obj.eps_x0(net(x, obj.s_of(tt)), x, tt)
        ab, abp = float(abar[t]), float(abar[tp])
        if clip:
            x0 = x0.clamp(-1.0, 1.0)
            eps = (x - ab ** 0.5 * x0) / (1 - ab) ** 0.5
        if sampler == "ddim":
            x = abp ** 0.5 * x0 + (1 - abp) ** 0.5 * eps
            continue
        beta = 1 - ab / abp
        mean = (abp ** 0.5 * beta / (1 - ab)) * x0 + ((1 - beta) ** 0.5 * (1 - abp) / (1 - ab)) * x
        if tp > 0:
            var = (1 - abp) / (1 - ab) * beta
            x = mean + var ** 0.5 * _randn(x.shape, gen, x.device)
        else:
            x = mean
    return x

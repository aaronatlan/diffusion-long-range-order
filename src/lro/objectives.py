"""Training objectives: DDPM (noise prediction) and flow matching (velocity prediction).

Both follow 6.7960 lec 16. One network net(x_t, s) serves both; only the way x_t is
built, the target and the meaning of s change (NOTATION: s is the time passed to the network).

DDPM (Ho et al. 2020; lec 16 "From predicting mean to predicting noise")
---------------------------------------------------------------------------
Forward process, closed form:
    q(x_t | x_0) = N( sqrt(abar_t) x_0, (1 - abar_t) I ),  i.e.  x_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) eps.
T = 1000 discrete steps, cosine schedule (Nichol & Dhariwal 2021, beyond the course):
    abar(t) = f(t) / f(0),   f(t) = cos^2( (t/T + 0.008) / 1.008 * pi/2 ),
    beta_t = 1 - abar_t / abar_{t-1}, clipped at 0.999.
Why cosine rather than the linear schedule of Ho et al.: the linear one destroys the image too
early (abar is already tiny for half of the steps), so many training steps are wasted on almost
pure noise. Cosine spreads the SNR more evenly in log scale.
Training: t ~ Uniform{1, ..., T}, the network gets s = t / T (1 = pure noise) and predicts eps
(or x_0); loss = mean squared error with weight w_t = 1 (the "simple" loss of lec 16).

Flow matching (Lipman et al. 2023; lec 16 "Flow Matching: Training")
------------------------------------------------------------------------------
Linear interpolation between noise z ~ N(0, I) (t = 0) and data x (t = 1):
    x_t = (1 - t) z + t x,     conditional velocity  v = d x_t / dt = x - z.
Training: t ~ Uniform(0, 1), the network gets s = t and regresses v (MSE). Regressing the
conditional velocity has the same gradients as regressing the marginal one (lec 16), whose ODE
transports the noise distribution onto the data distribution.

Same SNR, different parametrizations (lec 16 "Relation: Flow Matching vs. Diffusion")
---------------------------------------------------------------------------------------
Both write x_t = alpha x_0 + sigma * (standard Gaussian), with (alpha, sigma) = (sqrt(abar),
sqrt(1 - abar)) for DDPM and (t, 1 - t) for flow matching. What a denoiser can do at a given time
depends only on the signal-to-noise ratio SNR = alpha^2 / sigma^2 (dividing x_t by a constant
changes nothing). So every comparison between the two methods is made at equal SNR:
    DDPM: SNR = abar / (1 - abar);   FM: SNR = t^2 / (1 - t)^2;
    t_FM(SNR) = sqrt(SNR) / (1 + sqrt(SNR)),   abar(SNR) = SNR / (1 + SNR).
"""

from __future__ import annotations

import math

import torch


class DDPM:
    name = "ddpm"

    def __init__(self, T: int = 1000, pred: str = "eps"):
        if pred not in ("eps", "x0"):
            raise ValueError(f"DDPM predicts eps or x0, not {pred!r}")
        self.T, self.pred = T, pred
        t = torch.arange(T + 1, dtype=torch.float64)
        f = torch.cos((t / T + 0.008) / 1.008 * math.pi / 2) ** 2
        abar = f / f[0]
        beta = (1 - abar[1:] / abar[:-1]).clamp(max=0.999)
        # recompute abar from the clipped betas so that the two are exactly consistent
        self.abar = torch.cat([torch.ones(1, dtype=torch.float64), torch.cumprod(1 - beta, 0)])
        self.beta = torch.cat([torch.zeros(1, dtype=torch.float64), beta])   # beta[0] unused

    # -- forward process ---------------------------------------------------------------------
    def coeffs(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(alpha, sigma) = (sqrt(abar_t), sqrt(1 - abar_t)) for integer steps t, shape (B,)."""
        ab = self.abar[t.cpu()]              # float64 table on the CPU (MPS has no float64)
        return ab.sqrt().float().to(t.device), (1 - ab).sqrt().float().to(t.device)

    def s_of(self, t: torch.Tensor) -> torch.Tensor:
        return t.float() / self.T

    def snr(self, t: torch.Tensor) -> torch.Tensor:
        ab = self.abar[t.cpu()]
        return ab / (1 - ab)

    def loss(self, net, x0: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
        """With ``gen`` (a CPU generator), t and the noise come from it (fixed validation noise,
        without touching the global random streams)."""
        B = x0.shape[0]
        if gen is None:
            t = torch.randint(1, self.T + 1, (B,), device=x0.device)
            eps = torch.randn_like(x0)
        else:
            t = torch.randint(1, self.T + 1, (B,), generator=gen).to(x0.device)
            eps = torch.randn(x0.shape, generator=gen).to(x0.device)
        a, s = self.coeffs(t)
        xt = a[:, None, None, None] * x0 + s[:, None, None, None] * eps
        out = net(xt, self.s_of(t))
        target = eps if self.pred == "eps" else x0
        return ((out - target) ** 2).mean()

    # -- from a network output to the two quantities samplers need -----------------------------
    def eps_x0(self, out: torch.Tensor, xt: torch.Tensor, t: torch.Tensor):
        """(eps_hat, x0_hat) from the network output at steps t."""
        a, s = (c[:, None, None, None] for c in self.coeffs(t))
        if self.pred == "eps":
            return out, (xt - s * out) / a
        return (xt - a * out) / s, out


class FlowMatching:
    name = "fm"

    def __init__(self, pred: str = "v"):
        if pred != "v":
            raise ValueError("flow matching predicts the velocity v")
        self.pred = pred

    def coeffs(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return t.float(), (1 - t).float()

    def s_of(self, t: torch.Tensor) -> torch.Tensor:
        return t.float()

    def snr(self, t: torch.Tensor) -> torch.Tensor:
        return t.double() ** 2 / (1 - t.double()) ** 2

    def loss(self, net, x0: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
        B = x0.shape[0]
        if gen is None:
            t = torch.rand(B, device=x0.device)
            z = torch.randn_like(x0)
        else:
            t = torch.rand(B, generator=gen).to(x0.device)
            z = torch.randn(x0.shape, generator=gen).to(x0.device)
        tt = t[:, None, None, None]
        xt = (1 - tt) * z + tt * x0
        return ((net(xt, t) - (x0 - z)) ** 2).mean()

    @staticmethod
    def x0_from_v(v: torch.Tensor, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """x_hat = x_t + (1 - t) v_hat (follow the straight line to t = 1)."""
        return xt + (1 - t)[:, None, None, None] * v


def make(objective: str, pred: str = ""):
    if objective == "ddpm":
        return DDPM(pred=pred or "eps")
    if objective == "fm":
        return FlowMatching(pred=pred or "v")
    raise ValueError(f"unknown objective {objective!r}")


def t_fm_of_snr(snr: float) -> float:
    r = math.sqrt(snr)
    return r / (1 + r)


def abar_of_snr(snr: float) -> float:
    return snr / (1 + snr)

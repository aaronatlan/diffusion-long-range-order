"""Denoising trajectories: when does a sample decide its orientation(s)?

Same flow-matching Heun sampler (50 steps) and same starting noise as samplers.sample. Along the
path we keep
  x_t           the current noisy image (the usual "noise to image" strip), and
  x0_hat(x_t)   the network's current guess of the final image, x_t + (1 - t) v_hat.
Early guesses are faint (peaks ~0.3 instead of 1), so each guess is contrast-stretched before the
spots are detected. Local orientation: psi_m of each point over its nearest-neighbour bonds
(m = 6 for the triangular lattice, 10 for Penrose edges, as in make_figures.local_colour), then
averaged over the points within SMOOTH_A lattice spacings, so a domain shows as one flat colour.

Two figures (results/figures/):
  trajectory_128.png   rows = models, columns = times; background colour = orientation map
  freezing_128.png     "how much of the final orientation map is already decided at time t":
                       A(t) = mean over the final points of cos(m (theta_t - theta_final)), where
                       theta_t is read at the nearest point of the time-t guess (0 if none within
                       a). Mean over N_CURVE samples per model, band = +- one standard error.
Curve data: results/freezing_128.npz (one array (N_CURVE, len(CURVE_TIMES)) per model), so the notebook
can replot it without the 7 minutes of sampling.
Usage: python scripts/figure_trajectory.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

import make_figures as F      # style and OUT
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from lro import objectives as O
from lro import patterns as P
from lro import samplers as SA
from lro.config import RunCfg, geometry
from lro.detect import detect
from lro.models import build
from lro.training import RUNS_DIR

SIZE = 128
A = geometry(SIZE).a_px
TIMES = (0.04, 0.1, 0.2, 0.3, 0.5, 1.0)                 # guesses: where the orientations get decided
NOISY_TIMES = (0.2, 0.4, 0.6, 0.8, 0.9, 1.0)
# the U-Net switches the whole image to one orientation within a single step of the 50-step sampler
# (t = 0.04 -> 0.06): its row is a zoom, the same ODE integrated with 250 steps (same final sample)
ZOOM = {"TR_unet_fm-v_128_s0": ((0.04, 0.044, 0.048, 0.052, 0.056, 1.0), 250)}         # top strip: where the image visibly appears
CURVE_TIMES = tuple(np.round(np.arange(0.02, 1.0, 0.02), 2)) + (1.0,)
SMOOTH_A = 1.6
N_CURVE = 16
ROWS = (("TR_hrf18_fm-v_128_s0", "TR, CNN R = 18"),
        ("TR_unet_fm-v_128_s0", "TR, U-Net"),
        ("PEN_hrf18_fm-v_128_s0", "PEN, CNN R = 18"),
        ("PENR_hrf18_fm-v_128_s0", "PENR, CNN R = 18"))
CMAP = plt.get_cmap("twilight_shifted")


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load(run: str, dev: str = "cpu"):
    cfg = RunCfg.load(RUNS_DIR / run / "config.json")
    net = build(cfg).eval()
    net.load_state_dict(torch.load(RUNS_DIR / run / "ema_30000.pt", map_location="cpu",
                                   weights_only=False)["ema"])
    return cfg, net.to(dev)


@torch.no_grad()
def trajectory(net, n: int = 1, seed: int = 0, times=TIMES, steps: int = 50, dev: str = "cpu"):
    """{t: (x_t, x0_hat)}, each (n, SIZE, SIZE) in [0, 1]. n = 1 gives the same sample as
    samplers.sample(net, obj, 1, SIZE, "heun", 50, seed)."""
    gen = torch.Generator().manual_seed(seed)
    x = SA._randn((n, 1, SIZE, SIZE), gen, dev)
    h = 1.0 / steps
    keep = {int(round(t * steps)): t for t in times}
    out = {}
    to01 = lambda z: np.clip((z[:, 0].cpu().numpy() + 1) / 2, 0, 1)
    for i in range(steps):
        t = torch.full((n,), i * h, device=dev)
        d = net(x, t)
        if i in keep:
            out[keep[i]] = (to01(x), to01(O.FlowMatching.x0_from_v(d, x, t)))
        x_next = x + h * d
        if i < steps - 1:                     # Heun, as in samplers._fm
            x_next = x + 0.5 * h * (d + net(x_next, t + h))
        x = x_next
    if steps in keep:
        out[keep[steps]] = (to01(x), to01(x))
    return out


def stretch(img: np.ndarray) -> np.ndarray:
    """Contrast stretch of a (possibly faint) guess so that its spots have height ~1."""
    med = np.median(img)
    return np.clip((img - med) / max(np.percentile(img, 99.5) - med, 1e-6), 0.0, 1.3)


def orientation(pts: np.ndarray, family: str) -> np.ndarray:
    """Smoothed unit-modulus psi_m per point (complex), m = 6 (TR) or 10 (PEN, PENR)."""
    if family in ("PEN", "PENR"):
        m, lo, hi = 10, 0.85 * P.PEN_EDGE * A, 1.15 * P.PEN_EDGE * A
    else:
        m, lo, hi = 6, 0.0, 1.3 * A
    tree = cKDTree(pts)
    psi = np.zeros(len(pts), complex)
    for i, nb in enumerate(tree.query_ball_point(pts, hi)):
        d = pts[[j for j in nb if j != i]] - pts[i]
        d = d[np.hypot(d[:, 0], d[:, 1]) >= lo]
        if len(d):
            psi[i] = np.mean(np.exp(1j * m * np.arctan2(d[:, 1], d[:, 0])))
    sm = np.array([psi[nb].mean() for nb in tree.query_ball_point(pts, SMOOTH_A * A)])
    return sm / np.maximum(np.abs(sm), 1e-9)


def guess_points(img: np.ndarray) -> np.ndarray:
    return detect(stretch(img)).points


def orientation_rgba(pts: np.ndarray, psi: np.ndarray) -> np.ndarray:
    """Pixel map: colour of the nearest point's orientation, transparent farther than a."""
    yy, xx = np.mgrid[0:SIZE, 0:SIZE] + 0.5
    dist, idx = cKDTree(pts).query(np.c_[xx.ravel(), yy.ravel()])
    rgba = CMAP((np.angle(psi[idx]) / (2 * np.pi)) % 1.0)
    rgba[:, 3] = np.where(dist <= A, 0.85, 0.0)
    return rgba.reshape(SIZE, SIZE, 4)


def agreement(pts_t, psi_t, pts_f, psi_f) -> float:
    if len(pts_t) < 3:
        return 0.0
    dist, idx = cKDTree(pts_t).query(pts_f)
    c = np.real(psi_t[idx] * np.conj(psi_f))
    return float(np.mean(np.where(dist <= A, c, 0.0)))


def figure_maps(seed: int = 1, rows=ROWS, out: Path | None = None) -> Path:
    """Two panels with their own time axes: (a) the noisy image x_t of the first model, (b) the
    guesses x0_hat of every model at earlier times, with an orientation colour bar."""
    dev = device()
    nc = len(TIMES)
    fig = plt.figure(figsize=(2.05 * nc, 2.25 + 2.05 * len(rows) + 1.3), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[2.25, 2.05 * len(rows) + 1.1], hspace=0.04)
    ax_top = top.subplots(1, nc)
    ax_bot = bottom.subplots(len(rows), nc, squeeze=False)
    for i, (run, title) in enumerate(rows):
        cfg, net = load(run, dev)
        row_times, steps = ZOOM.get(run, (TIMES, 50))
        traj = trajectory(net, 1, seed=seed, times=sorted(set(row_times) | set(NOISY_TIMES)), steps=steps, dev=dev)
        if i == 0:
            for j, t in enumerate(NOISY_TIMES):
                ax_top[j].imshow(traj[t][0][0], cmap="gray_r", vmin=0, vmax=1)
                ax_top[j].set_title(f"t = {t:g}", fontsize=9)
            ax_top[0].set_ylabel(title, fontsize=8)
        for j, t in enumerate(row_times):
            ax = ax_bot[i, j]
            img = stretch(traj[t][1][0])
            ax.imshow(img, cmap="gray_r", vmin=0, vmax=1.3, extent=(0, SIZE, SIZE, 0))
            pts = detect(img).points
            if len(pts) > 5:
                ax.imshow(orientation_rgba(pts, orientation(pts, cfg.family)), extent=(0, SIZE, SIZE, 0))
                ax.scatter(pts[:, 0], pts[:, 1], s=1.5, c=F.INK, linewidths=0)
            ax.set_xlim(0, SIZE); ax.set_ylim(SIZE, 0)
            if run in ZOOM:
                ax.set_title(f"t = {t:g}", fontsize=9, color=F.ORANGE, fontweight="bold")
            else:
                ax.set_title(f"t = {t:g}", fontsize=8.5)
        ax_bot[i, 0].set_ylabel(title + ("\n(zoom on t = 0.04 to 0.056)" if run in ZOOM else ""), fontsize=8)
    for ax in list(ax_top) + list(ax_bot.ravel()):
        ax.set_xticks([]); ax.set_yticks([])
    top.suptitle("(a) The noisy image x_t along the sampling path, from t = 0.2 to the final sample "
                 "(t = 0 is pure noise).", x=0.01, ha="left", fontsize=9.5)
    bottom.suptitle("(b) The network's guess of the final image at EARLIER times (t = 0.04 to 0.5, then the final sample),\n"
                    "coloured by the estimated local orientation (modulo the pattern's symmetry): a sharp colour change marks a domain wall.\n"
                    "Same starting noise (seed 1) in every row. The agreement curve (freezing_128.png) measures the same thing on 16 samples.\n"
                    "U-Net row: zoom (orange times, this seed only), its guess goes from two orientations to one between t = 0.04 and 0.056\n"
                    "(same ODE solved with 250 steps instead of 50; same final sample).",
                    x=0.01, ha="left", fontsize=9.5)
    # one colour bar, two scales: the colour is the angle of psi_m, so it wraps every 360/m degrees
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=mcolors.Normalize(0, 1))
    cb = bottom.colorbar(sm, ax=ax_bot[-1, :], location="bottom", shrink=0.45, aspect=45, pad=0.02)
    pos = [0, 0.25, 0.5, 0.75, 1]
    cb.set_ticks(pos, labels=[f"{36 * x:g}°" for x in pos], fontsize=7)
    cb.set_label("local orientation, PEN and PENR rows (the colours repeat every 36°)", fontsize=8)
    sec = cb.ax.secondary_xaxis("top")
    sec.set_ticks(pos, labels=[f"{60 * x:g}°" for x in pos], fontsize=7)
    sec.set_xlabel("local orientation, TR rows (the colours repeat every 60°)", fontsize=8)
    out = out or F.OUT / f"trajectory_{SIZE}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def freezing_curves(rows=ROWS, n: int = N_CURVE, seed: int = 100) -> dict:
    dev = device()
    res = {}
    for run, title in rows:
        cfg, net = load(run, dev)
        traj = trajectory(net, n, seed=seed, times=CURVE_TIMES, dev=dev)
        A_t = np.zeros((n, len(CURVE_TIMES)))
        for k in range(n):
            pf = guess_points(traj[1.0][1][k]); sf = orientation(pf, cfg.family)
            for j, t in enumerate(CURVE_TIMES):
                pt = guess_points(traj[t][1][k])
                A_t[k, j] = agreement(pt, orientation(pt, cfg.family) if len(pt) >= 3 else None, pf, sf)
        res[title] = A_t
    return res


CURVES = Path(__file__).resolve().parents[1] / "results" / f"freezing_{SIZE}.npz"


def figure_freezing(res: dict | None = None, out: Path | None = None) -> Path:
    """Plot the curves; without res, read them from results/freezing_128.npz (written by main)."""
    if res is None:
        z = np.load(CURVES)
        res = {str(k): z[k] for k in z.files}
    colours = {"TR, CNN R = 18": F.FAM_COLOUR["TR"], "TR, U-Net": F.INK,
               "PEN, CNN R = 18": F.FAM_COLOUR["PEN"], "PENR, CNN R = 18": F.FAM_COLOUR["PENR"]}
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    t = np.array(CURVE_TIMES)
    for title, A_t in res.items():
        m, se = A_t.mean(0), A_t.std(0) / np.sqrt(len(A_t))
        ax.plot(t, m, color=colours.get(title, F.INK2), label=title)
        ax.fill_between(t, m - se, m + se, color=colours.get(title, F.INK2), alpha=0.2, lw=0)
    ax.axhline(1.0, color=F.INK2, lw=0.6, ls=":")
    ax.set_xlim(0, 1); ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("t_FM (0 = pure noise, 1 = final sample)")
    ax.set_ylabel("mean cos m(θ_t − θ_final)\n(agreement with the final map)")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title(f"When is the orientation decided? (mean of {len(next(iter(res.values())))} samples per model, "
                 "± 1 s.e.)", fontsize=9, loc="left")
    fig.tight_layout()
    out = out or F.OUT / f"freezing_{SIZE}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    print("written", figure_maps())
    res = freezing_curves()
    np.savez_compressed(CURVES, **res)
    for k, v in res.items():
        m = v.mean(0)
        print(k, " ".join(f"{t:g}:{m[j]:.2f}" for j, t in enumerate(CURVE_TIMES) if j % 5 == 1 or t == 1.0))
    print("written", figure_freezing(res))

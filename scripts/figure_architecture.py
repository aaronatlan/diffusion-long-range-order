"""Architecture diagrams of the two trained denoisers, in the style of the 6.7960 slides.

results/figures/architecture_cnn.{pdf,png}   the hard-receptive-field CNN (write-up)
results/figures/architecture_unet.{pdf,png}  the reference U-Net (notebook)

Conventions:
- tensors are C x H x W volumes: the front face is the spatial grid, depth is channels (lec 4);
- the input and output are real images: the noisy input x_t at t = 0.5 (a held-out TR image) and
  the guess x0_hat = x_t + (1 - t) v_hat of the trained models (one network evaluation, not a
  generated sample, lec 16);
- the time MLP is drawn as a graph of neurons (lec 3); residual blocks with their identity path (lec 8);
- the receptive field is traced backwards through the 3x3 layers (lec 4: stacked 3x3 kernels).
Colours (shared with the rest of the project): blue = sees neighbouring positions, grey = pointwise
on the current grid or a lossless 2x2 rearrangement, orange = noise-level conditioning, pink =
mixes all positions (GroupNorm statistics, self-attention).
Everything drawn is read from src/lro/models/hardrf.py and unet.py. A layout check refuses to save
a figure whose labels overlap or leave the canvas.

Usage: python scripts/figure_architecture.py
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle, FancyArrowPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lro import data as DATA                       # noqa: E402
from lro import objectives as O                    # noqa: E402
from lro.config import RunCfg                      # noqa: E402
from lro.models import build                       # noqa: E402

FIG = ROOT / "results" / "figures"
INK, MUTED, RULE = "#17212b", "#66727c", "#d1d7dd"
SPATIAL = ("#dbe9f7", "#2a78d6")     # (fill, edge)
POINT = ("#eeede9", "#6b6a66")
TIME = ("#fde8dc", "#eb6834")
GLOBAL = ("#f8dfea", "#c2417a")
ATTN = ("#efe3f3", "#8a4fa3")
R_SHOWN = 34                          # the CNN of the figure: n_s = 8


def _shade(hex_, f):
    c = np.array(matplotlib.colors.to_rgb(hex_))
    return tuple(np.clip(c * f, 0, 1))


class Canvas:
    """Axes in pixel-like units, y pointing down, with a registry of labels for the layout check."""

    def __init__(self, w, h, inches):
        self.fig, self.ax = plt.subplots(figsize=inches)
        self.fig.subplots_adjust(0, 0, 1, 1)
        self.ax.set(xlim=(0, w), ylim=(h, 0), aspect="equal")
        self.ax.axis("off")
        self.labels = []

    def txt(self, x, y, s, fs=10.5, c=INK, ha="left", va="center", bold=False, **kw):
        t = self.ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va=va, linespacing=1.2,
                         weight="bold" if bold else "normal", zorder=kw.pop("zorder", 7), **kw)
        self.labels.append(t)
        return t

    def line(self, x, y, X, Y, c=MUTED, lw=0.9, ls="-", z=1):
        self.ax.plot([x, X], [y, Y], c=c, lw=lw, ls=ls, zorder=z, solid_capstyle="round")

    def arrow(self, x, y, X, Y, c=MUTED, lw=1.2, ls="-", rad=0.0, ms=10):
        self.ax.add_patch(FancyArrowPatch((x, y), (X, Y), arrowstyle="-|>", mutation_scale=ms, linewidth=lw,
                                          color=c, ls=ls, connectionstyle=f"arc3,rad={rad}", zorder=2))

    def box(self, x, y, w, h, s="", style=POINT, fs=10.5, lw=1.1):
        self.ax.add_patch(Rectangle((x, y), w, h, fc=style[0], ec=style[1], lw=lw, zorder=3))
        if s:
            self.txt(x + w / 2, y + h / 2, s, fs, ha="center")

    def node(self, x, y, r=4.0, fc="white", ec=MUTED, lw=0.8):
        self.ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=lw, zorder=5))

    def tensor(self, x, y, w, h, d, style=POINT, grid=5, depth=4, label=None, fs=9.5):
        """Gridded cube: front face w x h (the H x W grid) at (x, y), depth d (channels, `depth` slices)
        going up-right. The grid is continued on the top and side faces."""
        fc, ec = style
        P = self.ax.add_patch
        P(Polygon([(x, y), (x + d, y - d / 2), (x + w + d, y - d / 2), (x + w, y)], fc="#fafbfc", ec=ec,
                  lw=0.9, zorder=3))
        P(Polygon([(x + w, y), (x + w + d, y - d / 2), (x + w + d, y + h - d / 2), (x + w, y + h)], fc=_shade(fc, 0.94),
                  ec=ec, lw=0.9, zorder=3))
        P(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=1.0, zorder=4))
        for k in range(1, grid):
            u, v = x + k * w / grid, y + k * h / grid
            self.line(u, y, u, y + h, c=ec, lw=0.3, z=6)                       # front, vertical
            self.line(x, v, x + w, v, c=ec, lw=0.3, z=6)                       # front, horizontal
            self.line(u, y, u + d, y - d / 2, c=ec, lw=0.3, z=6)               # top, along the depth
            self.line(x + w, v, x + w + d, v - d / 2, c=ec, lw=0.3, z=6)       # side, along the depth
        for k in range(1, depth):
            a = k / depth
            self.line(x + a * d, y - a * d / 2, x + w + a * d, y - a * d / 2, c=ec, lw=0.3, z=6)      # top
            self.line(x + w + a * d, y - a * d / 2, x + w + a * d, y + h - a * d / 2, c=ec, lw=0.3, z=6)  # side
        if label:
            self.txt(x + w / 2 + d / 2, y - d / 2 - 12, label, fs, c=MUTED, ha="center")

    def pave(self, x, yc, h, w, style=POINT, label=None, fs=9.5):
        """Tensor drawn as a slab: front face w (channels) x h (spatial size), depth 0.42 h going up-right
        (the other spatial axis), the whole volume vertically centred on yc. Returns (right end, front top, dy)."""
        fc, ec = style
        dx, dy = 0.42 * h, 0.30 * h
        y = yc - h / 2 + dy / 2
        P = self.ax.add_patch
        P(Polygon([(x + w, y), (x + w + dx, y - dy), (x + w + dx, y + h - dy), (x + w, y + h)],
                  fc=_shade(fc, 0.9), ec=ec, lw=0.9, zorder=3))
        P(Polygon([(x, y), (x + dx, y - dy), (x + w + dx, y - dy), (x + w, y)], fc=_shade(fc, 1.03), ec=ec,
                  lw=0.9, zorder=3))
        P(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=1.0, zorder=4))
        if label:
            self.txt(x + (w + dx) / 2, y - dy - 12, label, fs, c=MUTED, ha="center")
        return x + w + dx, y, dy

    def image(self, x, y, s, img):
        self.ax.imshow(img, cmap="gray_r", vmin=0, vmax=1, extent=(x, x + s, y + s, y), zorder=3,
                       interpolation="nearest")
        self.ax.add_patch(Rectangle((x, y), s, s, fc="none", ec=MUTED, lw=0.8, zorder=4))

    def mlp(self, x0, y0, widths, dx=34, dy=8.5, r=3.0):
        cols = [[(x0 + i * dx, y0 + (k - (n - 1) / 2) * dy) for k in range(n)] for i, n in enumerate(widths)]
        for a, b in zip(cols, cols[1:]):
            for p in a:
                for q in b:
                    self.line(p[0] + r, p[1], q[0] - r, q[1], c="#f0b896", lw=0.4)
        for c in cols:
            for p in c:
                self.node(*p, r, fc="#fff7f0", ec=TIME[1])
        return cols

    def waves(self, x, y, w=40):
        q = np.linspace(0, 1, 90)
        for j, f in enumerate((1, 2, 4)):
            self.ax.plot(x + w * q, y - 12 + 12 * j + 4 * np.sin(2 * np.pi * f * q), c=TIME[1], lw=0.85, zorder=2)

    def check(self, name):
        """Refuse overlapping labels and labels outside the canvas."""
        self.fig.canvas.draw()
        r = self.fig.canvas.get_renderer()
        boxes = [t.get_window_extent(r) for t in self.labels]
        pad = 1.2 * self.fig.dpi / 72
        bad = [t.get_text() for t, b in zip(self.labels, boxes)
               if b.x0 < 0 or b.y0 < 0 or b.x1 > self.fig.bbox.width or b.y1 > self.fig.bbox.height]
        for (i, a), (j, b) in combinations(enumerate(boxes), 2):
            if a.padded(pad).overlaps(b.padded(pad)):
                bad.append((self.labels[i].get_text(), self.labels[j].get_text()))
        if bad:
            import os
            if os.environ.get("DRAFT"):
                print(f"{name}: layout problems", bad)
            else:
                raise RuntimeError(f"{name}: layout problems {bad}")

    def save(self, stem):
        for ext in ("pdf", "png"):
            self.fig.savefig(FIG / f"{stem}.{ext}", dpi=220, facecolor="white")
        plt.close(self.fig)
        return FIG / f"{stem}.pdf"


def legend(cv, x, y, kinds):
    names = {"spatial": (SPATIAL, "sees neighbouring positions (3×3 conv)"),
             "point": (POINT, "pointwise on the current grid, or lossless 2×2 rearrangement"),
             "time": (TIME, "noise-level conditioning"),
             "global": (GLOBAL, "mixes all positions (GroupNorm, attention)")}
    for k in kinds:
        style, label = names[k]
        cv.box(x, y - 6, 18, 12, style=style, lw=1.0)
        t = cv.txt(x + 25, y, label, 9.5, c=MUTED)
        cv.fig.canvas.draw()
        x += 25 + t.get_window_extent(cv.fig.canvas.get_renderer()).width * (cv.ax.get_xlim()[1] / cv.fig.bbox.width) + 28


def guesses(t=0.5, seed=3):
    """x_t (held-out TR image at t) and x0_hat of the R = 34 CNN and of the U-Net, in [0, 1]."""
    x = torch.from_numpy(np.asarray(DATA.load("TR", 128, "val")[7], dtype=np.float32))[None, None] / 127.5 - 1
    z = torch.randn(x.shape, generator=torch.Generator().manual_seed(seed))
    xt = t * x + (1 - t) * z
    tt = torch.full((1,), t)
    out = {}
    for run in ("TR_hrf34_fm-v_128_s0", "TR_unet_fm-v_128_s0"):
        cfg = RunCfg.load(ROOT / "runs" / run / "config.json")
        net = build(cfg).eval()
        net.load_state_dict(torch.load(ROOT / "runs" / run / "ema_30000.pt", map_location="cpu",
                                       weights_only=False)["ema"])
        with torch.no_grad():
            out[run] = O.FlowMatching.x0_from_v(net(xt, tt), xt, tt)[0, 0].numpy()
    to01 = lambda a: np.clip((a + 1) / 2, 0, 1)
    return to01(xt[0, 0].numpy()), {k: to01(v) for k, v in out.items()}


# ================================================================================================
# CNN
# ================================================================================================


def figure_cnn(xt, x0hat):
    cv = Canvas(1120, 836, (11.2, 8.36))
    T, L, A, B = cv.txt, cv.line, cv.arrow, cv.box
    T(28, 24, "Hard-receptive-field CNN: every output pixel sees exactly an R × R window", 18, bold=True)
    T(28, 52, f"128 × 128 images · 64 channels · 32 residual blocks · 1.5 to 2.5 M parameters · "
              f"shown: $n_s = 8$, $R = {R_SHOWN}$ px", 10.5, c=MUTED)

    # ---- noise-level stream
    yt = 98
    T(140, yt, "noise level $s$", 11, c=TIME[1], ha="center")
    A(196, yt, 214, yt, c=TIME[1])
    cv.waves(219, yt)
    T(236, yt + 27, "sin / cos", 9, c=TIME[1], ha="center")
    A(264, yt, 286, yt, c=TIME[1])
    cols = cv.mlp(301, yt, (4, 5, 5))
    T(348, yt + 34, "MLP 128 → 256 → 256", 9, c=MUTED, ha="center")
    A(375, yt, 400, yt, c=TIME[1])
    T(420, yt - 15, "$e(s)$", 12, c=TIME[1], ha="center")
    L(400, yt, 806, yt, c=TIME[1], lw=1.2)
    xblocks = [418, 492, 637, 711]
    for xx in xblocks:
        A(xx + 22, yt, xx + 22, 178, c=TIME[1], lw=0.95)
    T(822, yt, "one shared time embedding;\neach block has its own\nFiLM projection (panel 2)", 10, c=TIME[1])

    # ---- image stream
    yi, s = 178, 84                                   # top of the images, image size
    yc = yi + s / 2
    cv.image(28, yi, s, xt)
    T(28 + s / 2, yi - 16, "noisy input $x_t$", 10.5, ha="center")
    sc = s / 128
    w = R_SHOWN * sc
    cv.ax.add_patch(Rectangle((28 + s / 2 - w / 2, yc - w / 2), w, w, fc="none", ec=TIME[1], lw=1.7, zorder=5))
    T(28 + s / 2, yi + s + 15, "1 × 128 × 128", 9.5, c=MUTED, ha="center")
    # pixel unshuffle, with a 2 x 2 -> 4 channels pictogram
    A(118, yc, 174, yc)
    cols4 = ["#ffc277", "#f1a6b1", "#a7cfea", "#b5d7b1"]
    for k in range(4):
        cv.ax.add_patch(Rectangle((124 + 7 * (k % 2), yc - 30 + 7 * (k // 2)), 7, 7, fc=cols4[k], ec="white",
                                  lw=0.4, zorder=5))
        cv.ax.add_patch(Rectangle((148 + 3.5 * k, yc - 26 - 1.75 * k), 3.5, 7, fc=cols4[k], ec="white", lw=0.3,
                                  zorder=5))
    A(140, yc - 23, 146, yc - 23, c=MUTED, lw=0.8, ms=6)
    T(144, yc + 22, "pixel\nunshuffle", 8.8, c=MUTED, ha="center")
    cv.pave(184, yc, 60, 5, label="4 × 64 × 64")
    A(236, yc, 282, yc)
    T(259, yc + 22, "1×1\nstem", 9, c=MUTED, ha="center")
    cv.pave(292, yc, 60, 20, label="64 × 64 × 64")
    A(366, yc, 410, yc)
    for xx in xblocks[:2]:
        cv.pave(xx, yc, 60, 20, style=SPATIAL)
    T(587, yc + 2, "⋯", 20, c=SPATIAL[1], ha="center")
    A(600, yc, 630, yc)
    for xx in xblocks[2:]:
        cv.pave(xx, yc, 60, 20)
    T(797, yc - 4, "⋯", 20, c=MUTED, ha="center")
    L(412, yc + 52, 602, yc + 52, c=SPATIAL[1]); L(412, yc + 52, 412, yc + 46, c=SPATIAL[1])
    L(602, yc + 52, 602, yc + 46, c=SPATIAL[1])
    T(507, yc + 66, "$n_s$ = 8 blocks, 3×3 conv", 10, c=SPATIAL[1], ha="center")
    L(632, yc + 52, 814, yc + 52); L(632, yc + 52, 632, yc + 46); L(814, yc + 52, 814, yc + 46)
    T(723, yc + 66, "$32 - n_s$ = 24 blocks, 1×1 conv", 10, c=MUTED, ha="center")
    A(818, yc, 874, yc)
    T(846, yc + 22, "LN, SiLU,\n1×1 conv", 9, c=MUTED, ha="center")
    cv.pave(884, yc, 60, 5, label="4 × 64 × 64")
    A(946, yc, 990, yc)
    T(968, yc + 22, "pixel\nshuffle", 9, c=MUTED, ha="center")
    xo = 1000
    cv.image(xo, yi, s, x0hat)
    cv.ax.add_patch(Rectangle((xo + s / 2 - 2, yc - 2), 4, 4, fc=TIME[1], ec=TIME[1], zorder=6))
    T(xo + s / 2, yi - 22, "output $\\hat v$,\nshown as $\\hat x_0$", 10.5, ha="center")
    T(xo + s / 2, yi + s + 15, "1 × 128 × 128", 9.5, c=MUTED, ha="center")
    T(28, 318, f"Orange: the {R_SHOWN} × {R_SHOWN} window of the input that the marked output pixel depends on.",
      9.5, c=TIME[1])
    L(28, 350, 1092, 350, c=RULE)

    # ---- panel 1: inside a residual block
    y0 = 392
    T(28, y0, "1  Inside a residual block", 13.5, bold=True)
    xc = 150
    T(xc, y0 + 28, "$h_i$ : 64 × 64 × 64", 10.5, ha="center")
    A(xc, y0 + 38, xc, y0 + 50)
    B(72, y0 + 52, 156, 30, "LayerNorm over C", POINT, 10)
    A(xc, y0 + 83, xc, y0 + 94)
    B(72, y0 + 96, 156, 30, "FiLM", TIME, 10.5)
    T(40, y0 + 92, "$\\gamma_i, \\beta_i$", 10, c=TIME[1], ha="center")
    A(30, y0 + 111, 69, y0 + 111, c=TIME[1])
    A(xc, y0 + 127, xc, y0 + 147)
    T(xc + 18, y0 + 137, "SiLU", 9, c=MUTED)
    B(72, y0 + 149, 156, 32, "$k \\times k$ conv, 64 → 64", SPATIAL, 10)
    A(xc, y0 + 182, xc, y0 + 202)
    T(xc + 18, y0 + 192, "SiLU", 9, c=MUTED)
    B(72, y0 + 204, 156, 40, "1×1 conv, 64 → 64\nstarts at zero", POINT, 9.5)
    A(xc, y0 + 245, xc, y0 + 262)
    cv.node(xc, y0 + 274, 11, ec=INK, lw=1.1)
    T(xc, y0 + 274, "+", 14, ha="center", zorder=8)
    path = MPath([(xc, y0 + 40), (262, y0 + 40), (282, y0 + 52), (282, y0 + 100), (282, y0 + 220),
                  (282, y0 + 274), (xc + 30, y0 + 274)],
                 [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4])
    cv.ax.add_patch(PathPatch(path, fc="none", ec=INK, lw=1.15, zorder=1))
    A(xc + 30, y0 + 274, xc + 12, y0 + 274, c=INK)
    T(296, y0 + 160, "identity", 9.5, c=MUTED, rotation=90, ha="center")
    A(xc, y0 + 286, xc, y0 + 302)
    T(xc, y0 + 318, "$h_{i+1} = h_i + F_i(h_i, e(s))$", 10.5, ha="center")
    T(xc, y0 + 340, "$k = 3$ in the first $n_s$ blocks, 1 after", 9.5, c=MUTED, ha="center")

    # ---- panel 2: what stays local
    L(322, y0 - 8, 322, 752, c="#e1e5e9")
    x2 = 346
    T(x2, y0, "2  Local normalization + FiLM", 13.5, bold=True)
    gx, gy, gs, gd = 364, y0 + 52, 80, 40
    cv.tensor(gx, gy, gs, gs, gd, grid=5)
    c5 = gs / 5
    cv.ax.add_patch(Rectangle((gx + 4 * c5, gy + c5), c5, c5, fc="#7fb3e3", ec=SPATIAL[1], lw=0.9, zorder=5))
    cv.ax.add_patch(Polygon([(gx + gs, gy + c5), (gx + gs + gd, gy + c5 - gd / 2), (gx + gs + gd, gy + 2 * c5 - gd / 2),
                             (gx + gs, gy + 2 * c5)], fc="#7fb3e3", ec=SPATIAL[1], lw=0.9, zorder=5))
    T(gx + gs / 2, gy + gs + 14, "H × W", 9, c=MUTED, ha="center")
    T(gx + gs + gd / 2 + 6, gy + gs - 6, "C", 9.5, c=MUTED)
    T(518, y0 + 60, "LayerNorm: one position,\nits 64 channels only", 10)
    T(518, y0 + 104, "$\\mu_{hw} = \\frac{1}{64}\\sum_c h_{c,h,w}$", 12)
    T(x2, y0 + 168, "No other position enters the statistics.", 10, c=MUTED)
    T(x2, y0 + 206, "FiLM", 11, bold=True)
    T(x2 + 46, y0 + 206, "(one per block $i$)", 10, c=MUTED)
    T(x2 + 14, y0 + 244, "$e(s)$", 12, c=TIME[1], ha="center")
    A(x2 + 34, y0 + 244, x2 + 62, y0 + 244, c=TIME[1])
    B(x2 + 66, y0 + 226, 108, 36, "Linear$_i$\n256 → 128", TIME, 9.5)
    A(x2 + 178, y0 + 244, x2 + 204, y0 + 244, c=TIME[1])
    T(x2 + 238, y0 + 230, "$\\gamma_i \\in \\mathbb{R}^{64}$", 11.5, c=TIME[1], ha="center")
    T(x2 + 238, y0 + 258, "$\\beta_i \\in \\mathbb{R}^{64}$", 11.5, c=TIME[1], ha="center")
    T(x2 + 164, y0 + 300, "$\\tilde h_c = (1 + \\gamma_{i,c})\\,\\mathrm{LN}(h)_c + \\beta_{i,c}$", 12, ha="center")
    T(x2 + 164, y0 + 328, "the same scale and shift at every $(h, w)$", 9.5, c=MUTED, ha="center")

    # ---- panel 3: trace one output backwards
    L(712, y0 - 8, 712, 752, c="#e1e5e9")
    T(734, y0, "3  Where $R = 4n_s + 2$ comes from", 13.5, bold=True)
    T(734, y0 + 26, "Trace one output back (one axis, $n_s = 2$ drawn).", 9.5, c=MUTED)
    xs = np.linspace(800, 1058, 13)
    rows = [y0 + 66, y0 + 128, y0 + 190]
    mid = 6
    for lev in range(2):
        for j in range(13):
            for k in (j - 1, j, j + 1):
                if 0 <= k < 13:
                    on = abs(j - mid) <= lev
                    L(xs[j], rows[lev] + 4, xs[k], rows[lev + 1] - 4, c=SPATIAL[1] if on else "#d9dee3",
                      lw=1.3 if on else 0.5)
    for lev, yy in enumerate(rows):
        for j, x in enumerate(xs):
            on = abs(j - mid) <= lev
            cv.node(x, yy, 4.2, fc="#c5e0f3" if on else "white", ec=SPATIAL[1] if on else "#aeb9c3")
        T(1076, yy, ["1", "3", "5"][lev], 10, c=SPATIAL[1], ha="center")
    yp = y0 + 248
    for j, x in enumerate(xs):
        for dx in (-5, 5):
            on = abs(j - mid) <= 2
            L(x, rows[2] + 4, x + dx, yp - 3, c=SPATIAL[1] if on else "#d9dee3", lw=1.0 if on else 0.45)
            cv.node(x + dx, yp, 2.7, fc="#c5e0f3" if on else "white", ec=SPATIAL[1] if on else "#aeb9c3")
    T(752, rows[0] + 31, "3×3", 9, c=MUTED)
    T(752, rows[1] + 31, "3×3", 9, c=MUTED)
    T(788, (rows[2] + yp) / 2, "unshuffle", 9, c=MUTED, ha="right")
    T(929, yp + 22, "5 grid sites = 10 input pixels", 10, c=SPATIAL[1], ha="center")
    T(929, yp + 56, "$R = 2\\,(2n_s + 1) = 4n_s + 2$", 15, c=SPATIAL[1], ha="center")
    T(929, yp + 84, "$n_s$ = 4, 8, 16 → $R$ = 18, 34, 66 px", 9.5, c=MUTED, ha="center")
    T(929, yp + 104, "the 1×1 blocks do not widen it", 9.5, c=MUTED, ha="center")

    # ---- footer
    L(28, 766, 1092, 766, c=RULE)
    T(28, 782, "Flow matching, $s = t$. Images: one denoising step of a held-out TR image at $t = 0.5$ "
               "(not a generated sample), $\\hat x_0 = x_t + (1 - t)\\,\\hat v$.", 9, c=MUTED)
    T(28, 802, "The receptive field bounds one network evaluation, not the whole sampling trajectory.", 9, c=MUTED)
    legend(cv, 28, 824, ("spatial", "point", "time"))
    cv.check("CNN")
    return cv.save("architecture_cnn")


# ================================================================================================
# U-Net
# ================================================================================================


def figure_unet(xt, x0hat):
    cv = Canvas(1120, 800, (11.2, 8.0))
    T, L, A, B = cv.txt, cv.line, cv.arrow, cv.box
    T(28, 24, "Reference U-Net: multiscale features, global interactions", 18, bold=True)
    T(28, 52, "128 × 128 images · 6.61 M parameters · 2 ResBlocks per encoder level, 3 per decoder level",
      10.5, c=MUTED)
    # noise-level stream
    yt = 100
    T(290, yt, "noise level $s$", 11, c=TIME[1], ha="center")
    A(344, yt, 362, yt, c=TIME[1])
    cv.waves(367, yt)
    A(412, yt, 432, yt, c=TIME[1])
    cv.mlp(446, yt, (4, 4, 4), dx=30)
    T(476, yt - 28, "MLP 128 → 128 → 128", 8.6, c=MUTED, ha="center")
    A(512, yt, 540, yt, c=TIME[1])
    T(548, yt, "shared embedding; each ResBlock\nhas its own FiLM projection", 10, c=TIME[1])
    L(536, yt, 536, 116, c=TIME[1], lw=0.9)
    L(200, 116, 920, 116, c=TIME[1], lw=0.9)
    A(200, 116, 200, 146, c=TIME[1], lw=0.9)
    A(920, 116, 920, 146, c=TIME[1], lw=0.9)
    # hourglass: one slab per ResBlock (2 per encoder level, 3 per decoder level)
    H_RES = {128: 70, 64: 54, 32: 40, 16: 28}
    W_CH = {32: 7, 64: 11, 128: 16}
    levels = [(128, 32), (64, 64), (32, 128), (16, 128)]
    ycs = [205, 295, 372, 430]                       # vertical centres of the levels
    xenc = [196, 250, 304, 356]
    xdec = [810, 770, 734, 700]
    ends_e, ends_d, tops, bots = [], [], [], []
    for k, (res, ch) in enumerate(levels):
        st = ATTN if res == 16 else GLOBAL
        h, w = H_RES[res], W_CH[ch]
        x = xenc[k]
        for _ in range(2):
            x, yfront, dy = cv.pave(x, ycs[k], h, w, style=st)
            x += 3
        ends_e.append(x - 3)
        x = xdec[k]
        for _ in range(3):
            x, yfront, dy = cv.pave(x, ycs[k], h, w, style=st)
            x += 3
        ends_d.append(x - 3)
        tops.append(yfront - dy)
        bots.append(yfront + h)
        ymid = yfront + h / 2
        A(ends_e[k] + 8, ymid, xdec[k] - 8, ymid, c="#919da6", lw=0.9, ls="--")
        lab = f"{res} × {res}\n{ch} ch"
        if k == 0:
            T(214, 134, f"{res} × {res}, {ch} ch", 9.8)
            T(908, 134, f"{res} × {res}, {ch} ch", 9.8, ha="right")
        else:
            T(xenc[k] - 12, ymid, lab, 9.8, ha="right")
            T(ends_d[k] + 12, ymid, lab, 9.8)
    for k in range(3):
        A(xenc[k] + 12, bots[k] + 3, xenc[k + 1] + 12, tops[k + 1] - 3, c=INK)
        A(xdec[k + 1] + 12, tops[k + 1] - 3, xdec[k] + 12, bots[k] + 3, c=INK)
    T(540, 192, "concatenated encoder features (skip)", 9.5, c=MUTED, ha="center")
    T(112, 382, "stride-2\n3×3 conv", 9.5, c=MUTED, ha="center")
    T(1010, 382, "upsample ×2\n+ 3×3 conv", 9.5, c=MUTED, ha="center")
    T(xenc[3] - 12, 462, "+ attention", 9.5, c=ATTN[1], ha="right")
    T(ends_d[3] + 12, 462, "+ attention", 9.5, c=ATTN[1])
    # bottleneck
    A(ends_e[3] - 10, bots[3] + 3, 452, 484, c=INK)
    B(454, 472, 58, 28, "Res", GLOBAL, 10)
    A(514, 486, 526, 486, c=INK)
    B(528, 472, 84, 28, "Attention", ATTN, 9.5)
    A(614, 486, 626, 486, c=INK)
    B(628, 472, 58, 28, "Res", GLOBAL, 10)
    A(672, 484, xdec[3] + 12, bots[3] + 3, c=INK)
    T(570, 516, "16 × 16 bottleneck · 4 attention heads", 9.8, c=ATTN[1], ha="center")
    # images in and out
    s = 74
    cv.image(28, 168, s, xt)
    T(28 + s / 2, 152, "noisy input $x_t$", 10.5, ha="center")
    A(28 + s + 6, 205, 190, 205, c=INK)
    T(146, 191, "3×3 stem", 9, c=MUTED, ha="center")
    xo = 1022
    cv.image(xo, 168, s, x0hat)
    T(xo + s / 2, 146, "output $\\hat v$,\nas $\\hat x_0$", 10.5, ha="center")
    A(ends_d[0] + 6, 205, xo - 6, 205, c=INK)
    T((ends_d[0] + xo) / 2, 186, "GN, SiLU,\n3×3 conv", 9, c=MUTED, ha="center")
    T(28, 540, "Skip arrows are grouped: in the code each decoder ResBlock concatenates its own saved encoder "
               "feature map.", 9.3, c=MUTED)
    L(28, 556, 1092, 556, c=RULE)
    # why global
    T(28, 582, "Why one output can depend on the whole image", 13.5, bold=True)
    T(28, 610, "GroupNorm (in every ResBlock)", 11.5, c=GLOBAL[1], bold=True)
    cv.tensor(42, 640, 84, 62, 30, style=GLOBAL, grid=6)
    cv.ax.add_patch(Rectangle((42, 640), 84, 62, fc=GLOBAL[1], ec="none", alpha=0.18, zorder=5))
    T(84, 718, "all H × W positions", 9, c=MUTED, ha="center")
    T(168, 660, "Mean and variance are taken over every\nspatial position of a group of channels.", 10)
    T(168, 712, "A distant pixel changes these statistics,\nso the network is global even without attention.", 10,
      c=MUTED)
    L(560, 602, 560, 740, c="#e1e5e9")
    T(588, 610, "Self-attention at 16 × 16", 11.5, c=ATTN[1], bold=True)
    for x in (604, 634, 664, 694, 724):
        L(x, 690, 664, 650, c="#c6a9d4", lw=0.8)
        cv.node(x, 690, 5, ec=ATTN[1], lw=1.1)
    cv.node(664, 650, 6, fc="#efe3f3", ec=ATTN[1], lw=1.3)
    T(664, 714, "all 256 positions", 9, c=MUTED, ha="center")
    T(760, 656, "$A = \\mathrm{softmax}(QK^\\top / \\sqrt{d})$", 12, c=ATTN[1])
    T(760, 686, "$\\mathrm{Attention}(Q, K, V) = AV$", 11.5)
    T(588, 738, "Each query mixes values from every position.", 9.5, c=MUTED)
    L(28, 752, 1092, 752, c=RULE)
    T(28, 768, "Flow matching, $s = t$. Images: one denoising step of a held-out TR image at $t = 0.5$ "
               "(not a generated sample), $\\hat x_0 = x_t + (1 - t)\\,\\hat v$.", 8.8, c=MUTED)
    legend(cv, 28, 788, ("global", "time"))
    cv.check("U-Net")
    return cv.save("architecture_unet")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42})
    xt, g = guesses()
    print("written", figure_cnn(xt, g["TR_hrf34_fm-v_128_s0"]))
    print("written", figure_unet(xt, g["TR_unet_fm-v_128_s0"]))


if __name__ == "__main__":
    main()

"""Figures of the data families: point patterns, rendered images and their spectra.

Usage: python scripts/figure_families.py   (writes docs/figures/families_points.png and
docs/figures/families_images.png; seed fixed).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lro import patterns as P
from lro import render as R

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(3)
size = 128
box = size / 6

# point patterns
items = [(f, P.sample(f, rng, box)) for f in ("TF", "TR", "FIB", "PEN", "RSA", "POI")]
items += [("mosaic TR, D=4a", P.mosaic("TR", rng, box, 4.0)), ("mosaic PEN, D=6a", P.mosaic("PEN", rng, box, 6.0))]
fig, ax = plt.subplots(2, 4, figsize=(14, 7))
for a, (t, p) in zip(ax.ravel(), items):
    a.scatter(p[:, 0], p[:, 1], s=4, c="k")
    a.add_patch(plt.Rectangle((0, 0), box, box, fill=False, ec="r"))
    a.set_title(f"{t}  ({len(p)} pts)")
    a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(OUT / "families_points.png", dpi=110); plt.close(fig)

# images and spectra
imgs = {f: R.render(P.sample(f, rng, box), size) for f in ("TF", "TR", "FIB", "PEN", "RSA", "POI")}
imgs["mosaic TR D=4a"] = R.render(P.mosaic("TR", rng, box, 4.0), size)
ref = np.stack([R.render(P.sample("TR", rng, box), size) for _ in range(256)])
Pw, m, _ = R.power_spectrum(ref)
imgs["GRF(TR)"] = R.gaussian_field(rng, Pw, m, 1)[0]
han = np.outer(np.hanning(size), np.hanning(size))
fig, ax = plt.subplots(2, len(imgs), figsize=(2.5 * len(imgs), 5.4))
for j, (t, im) in enumerate(imgs.items()):
    ax[0, j].imshow(im, cmap="gray", vmin=0, vmax=1); ax[0, j].set_title(t)
    S = np.fft.fftshift(np.abs(np.fft.fft2((im - im.mean()) * han)) ** 2)
    ax[1, j].imshow(np.log1p(S)[32:96, 32:96], cmap="magma")
    for a in ax[:, j]:
        a.set_xticks([]); a.set_yticks([])
ax[0, 0].set_ylabel("image 128x128"); ax[1, 0].set_ylabel("log |FFT|^2 (centre)")
fig.tight_layout(); fig.savefig(OUT / "families_images.png", dpi=100); plt.close(fig)
print("written to", OUT)

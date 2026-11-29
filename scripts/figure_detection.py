"""Figure: detected blob centres over a zoom of each family (clean and noisy). Seed fixed.

Usage: python scripts/figure_detection.py  -> docs/figures/detection.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lro import detect as D
from lro import patterns as P
from lro import render as R

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
rng = np.random.default_rng(0)
size, a = 128, 6.0
fams = ["TF", "FIB", "PEN", "RSA", "POI"]
fig, ax = plt.subplots(2, len(fams), figsize=(3.2 * len(fams), 6.6))
for j, f in enumerate(fams):
    pts = P.sample(f, rng, size / a) * a
    for i, noise in enumerate((0.0, 0.1)):
        img = R.render(pts / a, size)
        if noise:
            img = np.clip(img + noise * rng.standard_normal(img.shape), 0, 1)
        det = D.detect(img)
        ax[i, j].imshow(img[:40, :40], cmap="gray", vmin=0, vmax=1, extent=(0, 40, 40, 0))
        sel = np.all((pts >= 0) & (pts < 40), axis=1)
        ax[i, j].scatter(pts[sel, 0], pts[sel, 1], s=40, facecolors="none", edgecolors="lime", label="true")
        dsel = np.all((det.points >= 0) & (det.points < 40), axis=1)
        ax[i, j].scatter(det.points[dsel, 0], det.points[dsel, 1], s=8, c="red", label="detected")
        ax[i, j].set_xlim(0, 40); ax[i, j].set_ylim(40, 0); ax[i, j].set_title(f"{f}, noise {noise}"); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
ax[0, 0].legend(loc="lower left", fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "detection.png", dpi=100)
print("written", OUT / "detection.png")

"""Coherence length against the CNN receptive field, from saved results only.

Run from the project root: python scripts/figure_xi_writeup.py
Writes the four-panel write-up figure (threshold 1/2). make_figures.fig_xi calls
render_figure(..., full=True) for the six-panel notebook figure, which adds the
0.8 threshold for the triangular lattice and power-law fits.
Reads saved 128 px wave summaries and run configurations, without model inference.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures"

# Colours checked with a colour-vision-deficiency validator (all pairs pass).
FM, DDPM, WIENER = "#2563a8", "#e0702e", "#1a9e77"
INK, MUTED, RULE = "#222222", "#6b6b6b", "#d9d9d9"
METHODS = {"fm": (FM, "o"), "ddpm": (DDPM, "s")}
# Columns separate orientation, rows separate the pattern, so each row compares fixed
# and random orientation at equal R. The U-Net sits in its own slot right of the R axis.
ROWS = (
    ("Triangular lattice", ("TF", "TR"), "xi", "1/2"),
    ("Penrose tiling", ("PEN", "PENR"), "xi", "1/2"),
)
ROW_08 = ("Triangular lattice", ("TF", "TR"), "xi08", "0.8")
UNET_X, SPLIT_X, XMAX, YMAX = 235, 172, 330, 150
WIENER_LS = (0, (6, 2, 1.5, 2))
STYLE = {
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 9.5, "axes.labelsize": 9.5, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "axes.edgecolor": "#888888", "axes.linewidth": 0.7,
    "xtick.color": "#888888", "ytick.color": "#888888",
    "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.7,
    "ytick.major.width": 0.7, "axes.spines.top": False, "axes.spines.right": False,
    "text.color": INK, "figure.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42,
}


def load_results():
    rows = {}
    for path in sorted((ROOT / "results").glob("W*/summary.json")):
        for result in json.loads(path.read_text()):
            name = result["run"]
            cfg = json.loads((ROOT / "runs" / name / "config.json").read_text())
            if cfg["size"] == 128:
                if name in rows:
                    raise ValueError(f"Duplicate summary for {name}")
                rows[name] = (cfg, result)
    return list(rows.values())


def _frac(ax, x):
    lo, hi = (np.log10(v) for v in ax.get_xlim())
    return (np.log10(x) - lo) / (hi - lo)


def _marker(ax, x, y, objective, *, hollow=False, censored="", ci=None, z=4):
    color, marker = METHODS[objective]
    if ci is not None and not censored and ci[1] - ci[0] > 3:
        ax.vlines(x, ci[0], ci[1], color=color, linewidth=1.1, zorder=z - 1)
    if censored:
        dy = 13 if censored == "above" else -11
        ax.annotate("", xy=(x, y + dy), xytext=(x, y), zorder=z - 1,
                    arrowprops={"arrowstyle": "-|>,head_length=0.35,head_width=0.18",
                                "color": color, "lw": 1.0, "shrinkA": 0, "shrinkB": 0})
    ax.plot(x, y, marker=marker, markersize=5.6 if marker == "o" else 5.0,
            linestyle="none", color=color, markeredgewidth=1.1,
            markerfacecolor="white" if hollow else color, zorder=z)


def _panel(ax, family, subset, wiener, key, size, fits):
    calib = json.loads((ROOT / f"results/calibration/{family}_{size}.json").read_text())
    floor = min(w for w, ok in zip(calib["window_sizes"], calib["usable"]) if ok)

    ax.set_xscale("log")
    ax.set_xlim(8, XMAX)
    ax.set_ylim(0, YMAX)
    ax.axhspan(0, floor, xmax=_frac(ax, SPLIT_X), color="#f1f1f1", lw=0, zorder=0)
    for yv in (32, 64, 96):
        ax.axhline(yv, color="#efefef", lw=0.6, zorder=0)
    ax.axhline(size, color="#9a9a9a", ls=(0, (1, 2)), lw=0.9, zorder=1)
    rr = np.geomspace(8, size, 60)
    ax.plot(rr, rr, color="#a8a8a8", ls=(0, (4, 3)), lw=0.9, zorder=1)
    ax.axvline(SPLIT_X, color=RULE, lw=0.8, zorder=1)

    # Wiener samples: one horizontal reference per family.
    ref = wiener[family]["samples"]
    y = ref[key]
    ax.plot([8, SPLIT_X], [y, y], color=WIENER, lw=1.5, ls=WIENER_LS, zorder=2)
    bound = {"above": r"\geq", "below": r"\leq", "": "="}[ref[f"{key}_censored"]]
    dag = r"$^\dagger$" if ref.get(f"{key}_unreliable") else ""
    top = y >= size - 24  # label goes under the line near the image width
    ax.text(SPLIT_X / 1.06, y + (-5 if top else 4),
            rf"$\mathrm{{Wiener}}\;{{{bound}}}\,{y:.0f}$" + dag, ha="right",
            va="top" if top else "bottom", fontsize=8, color=INK, zorder=5,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6, "alpha": 0.9})

    # Hard-receptive-field CNN (seed offsets are small and disclosed in the legend text).
    flagged = {}
    # Fixed draw order (extra seeds first, then FM under DDPM) whatever loader built `rows`.
    order = lambda t: (-t[0]["seed"], t[0]["objective"] != "fm", t[0]["n_s"] or 0)
    for cf, s in sorted(subset, key=order):
        if cf["model"] != "hardrf":
            continue
        off = {"fm": 0.965, "ddpm": 1.035}[cf["objective"]]
        off *= {0: 1.0, 1: 0.975, 2: 1.025}[cf["seed"]]
        _marker(ax, (4 * cf["n_s"] + 2) * off, s[key], cf["objective"],
                hollow=cf["seed"] != 0, censored=s[f"{key}_censored"], ci=s.get(f"{key}_ci"))
        if s.get(f"{key}_unreliable"):
            flagged.setdefault(4 * cf["n_s"] + 2, []).append((off, s[key]))
    # One dagger per flagged R group, above its highest flagged point.
    for field, pts in flagged.items():
        off, top_y = max(pts, key=lambda t: t[1])
        ax.text(field * (off if len(pts) == 1 else 1.0), top_y + 7, r"$\dagger$",
                ha="center", va="bottom", fontsize=9, color=INK, zorder=5)

    # Power-law fits on uncensored seed-0 values (notebook figure only).
    if fits and family != "PENR":
        lines = []
        for method, (color, _) in METHODS.items():
            pts = [(4 * cf["n_s"] + 2, s[key]) for cf, s in subset
                   if cf["model"] == "hardrf" and cf["seed"] == 0
                   and cf["objective"] == method and not s[f"{key}_censored"]]
            if len(pts) >= 3:
                x, yy = np.array(sorted(pts)).T
                beta, logc = np.polyfit(np.log(x), np.log(yy), 1)
                xx = np.geomspace(x.min(), x.max(), 80)
                ax.plot(xx, np.exp(logc) * xx ** beta, color=color, lw=1.0, alpha=0.55, zorder=2)
                lines.append(rf"{'FM' if method == 'fm' else 'DDPM'}: $\beta = {beta:.2f}$")
        for i, text in enumerate(lines):
            ax.text(0.03, 0.80 - 0.09 * i, text, transform=ax.transAxes, fontsize=8, color=INK)

    # Global U-Net reference in its own slot.
    unets = sorted(((cf, s) for cf, s in subset if cf["model"] == "unet"),
                   key=lambda t: t[0]["objective"] != "fm")
    assert unets and all(s[key] == size and s[f"{key}_censored"] == "above"
                         for _, s in unets), family
    for i, (cf, s) in enumerate(unets):
        dx = 1.0 if len(unets) == 1 else (0.955, 1.045)[i]
        _marker(ax, UNET_X * dx, s[key], cf["objective"], censored="above")

    ax.set_title(family, loc="left", fontsize=9, color=MUTED, pad=3)
    ax.xaxis.set_major_locator(FixedLocator([10, 18, 34, 66, 130, UNET_X]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "U-Net" if v == UNET_X else f"{v:.0f}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(FixedLocator([0, 32, 64, 96, 128]))
    ax.tick_params(axis="x", labelbottom=True)


def render_figure(rows, wiener, size=128, *, full=False, out=OUT):
    """Four write-up panels (threshold 1/2), or six notebook panels with 0.8 and fits."""
    layout = ROWS + ((ROW_08,) if full else ())
    # Start from matplotlib defaults so styles set by make_figures don't leak in.
    with plt.style.context("default"), plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(layout), 2, figsize=(7.0, 6.55 if full else 4.45),
                                 sharex=True, sharey=True)
        if full:
            fig.subplots_adjust(left=0.125, right=0.985, top=0.905, bottom=0.145,
                                hspace=0.40, wspace=0.10)
        else:
            fig.subplots_adjust(left=0.125, right=0.985, top=0.865, bottom=0.205,
                                hspace=0.36, wspace=0.10)
        for r, (_, families, key, threshold) in enumerate(layout):
            for c, family in enumerate(families):
                subset = [(cf, s) for cf, s in rows if cf["family"] == family]
                _panel(axes[r, c], family, subset, wiener, key, size, fits=full)
            axes[r, 0].set_ylabel(rf"$\xi_{{{threshold}}}$ (px)", labelpad=3)

        head_y = axes[0, 0].get_position().y1 + (0.048 if full else 0.07)
        for c, label in enumerate(("Fixed orientation", "Random orientation")):
            box = axes[0, c].get_position()
            fig.text((box.x0 + box.x1) / 2, head_y, label, ha="center", va="bottom", fontsize=11)
        for r, (label, *_rest) in enumerate(layout):
            box = axes[r, 0].get_position()
            fig.text(0.012, (box.y0 + box.y1) / 2, label, rotation=90, ha="left",
                     va="center", fontsize=11)
        for ax in axes[-1]:
            ax.set_xlabel(r"CNN receptive field $R$ (px, log scale)", labelpad=4)

        handles = [
            Line2D([], [], marker="o", ms=5.6, color=FM, ls="none", label="Flow matching"),
            Line2D([], [], marker="s", ms=5.0, color=DDPM, ls="none", label="DDPM"),
            Line2D([], [], marker="o", ms=5.6, mfc="white", mec=FM, mew=1.1, ls="none",
                   label="Extra FM seeds (TR)"),
            Line2D([], [], color=WIENER, lw=1.5, ls=WIENER_LS, label="Wiener samples"),
            Line2D([], [], color="#a8a8a8", lw=0.9, ls=(0, (4, 3)), label=r"$\xi = R$"),
            Line2D([], [], color="#9a9a9a", lw=0.9, ls=(0, (1, 2)), label="Image width"),
            Patch(facecolor="#f1f1f1", edgecolor="none", label="Below floor"),
        ]
        if full:
            handles.append(Line2D([], [], color="#888888", lw=1.0, alpha=0.7,
                                  label=r"Fit $\xi = cR^\beta$ (seed 0)"))
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.555, -0.005),
                   ncol=4, frameon=False, fontsize=8.3, columnspacing=1.0,
                   handlelength=1.8, handletextpad=0.5, borderaxespad=0.3)
        out = Path(out)
        out.mkdir(exist_ok=True)
        stem = f"xi_vs_R_{size}" if full else f"xi_vs_R_writeup_{size}"
        for suffix in ("png", "pdf"):
            path = out / f"{stem}.{suffix}"
            fig.savefig(path, dpi=300 if not full else 220)
            print(path)
        plt.close(fig)


def main():
    rows = load_results()
    wiener = json.loads((ROOT / "results/wiener/summary_128.json").read_text())["families"]
    render_figure(rows, wiener)
    render_figure(rows, wiener, full=True)


if __name__ == "__main__":
    main()

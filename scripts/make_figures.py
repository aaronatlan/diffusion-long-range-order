"""Figures of the analysis (PLAN section 5), from the run directories on the Mac.

Bring the results back first: bash scripts/fetch_results.sh ; then for each run
python scripts/jacobian.py --run runs/<name> (R_eff and gap to Wiener).

Figures (results/figures/, PNG):
  xi_vs_R_<size>.png     main figure: xi / a against R / a (log-log), per family (columns), for
                         xi_1/2 (top) and xi_0.8 (bottom, TF and TR); hard-RF CNN for both
                         methods, U-Net placed at its R_eff,90 (t_FM = 0.5), Wiener sampler, the
                         line xi = R (architecture hypothesis), the box and the measurement floor.
                         Censored values carry an arrow (up: xi >= value, down: xi <= value).
  reff_<size>.png        R_eff,90 against the noise level (t_FM), per family: hard-RF CNNs (one
                         line per R, light to dark = small to large R), U-Net, Wiener kernel R_W.
  wiener_mse_<size>.png  network MSE / Wiener MSE against t_FM (< 1: better than any linear
                         denoiser).
  gallery_<size>.png     samples with points coloured by local orientation (TR: angle of the
                         bond-orientational order psi_6) or local lattice phase (TF): domain walls
                         show up as colour changes.
Colours: categorical slots 1-3 of the default validated palette (blue = flow matching, orange =
DDPM, aqua = Wiener), always with a second cue (marker shape, line style, label).

Usage: python scripts/make_figures.py [--size 128] [--runs 'smoke/*/config.json']
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from lro import patterns as P
from lro import render as R
from lro.config import RunCfg, geometry
from lro.detect import detect
from lro.training import RUNS_DIR

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures"
WIENER = ROOT / "results" / "wiener"

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
METHOD = {"fm": (BLUE, "o", "flow matching"), "ddpm": (ORANGE, "s", "DDPM")}
NUDGE = {"fm": 0.95, "ddpm": 1.05}        # small horizontal offset so the two methods never hide each other
TICKS = [1, 2, 4, 8, 16, 32]
FAMILIES = ("TR", "TF", "PEN", "PENR")
UNET_FAMILIES = ("RSA", "MTF", "TR", "PENR", "PEN", "TF")   # figure 5, ordered by R_W
FAM_COLOUR = {"TR": "#2a78d6", "TF": "#eb6834", "PEN": "#1baf7a", "PENR": "#eda100", "MTF": "#e87ba4",
              "RSA": "#008300"}
HIGH = ("TR", "TF")                       # xi_0.8 exists only there (metrics.HIGH_FAMILIES)

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
    "legend.frameon": False, "lines.linewidth": 1.8, "lines.markersize": 7,
})


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------


def load_runs(size: int, pattern: str = "*/config.json") -> list[dict]:
    runs = []
    for cfg_path in sorted(RUNS_DIR.glob(pattern)):
        run = cfg_path.parent
        cfg = RunCfg.load(cfg_path)
        if cfg.size != size:
            continue
        samples = sorted((run / "samples").glob("*.json"), key=lambda p: p.stat().st_mtime)
        jac = sorted(run.glob("jacobian_ema*.json"), key=lambda p: p.stat().st_mtime)
        runs.append({"cfg": cfg, "dir": run,
                     "s": json.loads(samples[-1].read_text()) if samples else None,
                     "j": json.loads(jac[-1].read_text()) if jac else None,
                     "npy": sorted((run / "samples").glob("*.npy"))})
    return runs


def wiener_summary(size: int) -> dict:
    p = WIENER / f"summary_{size}.json"
    return json.loads(p.read_text())["families"] if p.exists() else {}


# ---------------------------------------------------------------------------------------------
# Figure 1: xi against R
# ---------------------------------------------------------------------------------------------


def _plot_xi(ax, x, s, key, color, marker, a, filled=True):
    if s is None or s.get(key) is None:
        return None
    y, c = s[key] / a, s[f"{key}_censored"]
    mfc = color if filled else SURFACE
    ax.plot([x], [y], marker=marker, color=color, mfc=mfc, mec=color, ls="none", zorder=3)
    if c in ("above", "below"):
        ax.annotate("", xy=(x, y * (1.35 if c == "above" else 1 / 1.35)), xytext=(x, y),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2), zorder=3)
    elif s.get(f"{key}_ci"):
        lo, hi = s[f"{key}_ci"]
        ax.plot([x, x], [lo / a, hi / a], color=color, lw=1.2, zorder=2)
    if s.get(f"{key}_unreliable"):
        ax.annotate("†", (x, y), textcoords="offset points", xytext=(5, 4), color=INK2)
    return (x, y) if c == "" else None


def measurement_floor(fam: str, size: int) -> float:
    """Smallest usable window of the family's calibration (px): 24 for TF and TR, 32 for PEN/PENR."""
    m = json.loads((ROOT / "results" / "calibration" / f"{fam}_{size}.json").read_text())
    return float(min(w for w, u in zip(m["window_sizes"], m["usable"]) if u))


KEY_TEXT = (
            "• filled: seed 0 (used in the fit)\n"
            "• hollow: seeds 1 and 2 (TR, flow matching)\n"
            "• vertical bar: 95 % bootstrap interval over images\n"
            "• arrow: censored, beyond the image size\n"
            "   or below the measurement floor\n"
            "• †: flagged unreliable by the\n"
            "   position-noise guard\n"
            "• ★ U-Net, placed at its R_eff,90 at t = 0.5\n"
            "   (side of the square holding 90 % of the\n"
            "   Jacobian mass)\n"
            "• FM and DDPM markers are shifted ±5 %\n"
            "   horizontally so they don't overlap")


def fig_xi(runs, wien, size):
    g = geometry(size)
    a, box = g.a_px, size / g.a_px
    keys = [("xi", "ξ at threshold 1/2"), ("xi08", "ξ at threshold 0.8")]
    fig, axes = plt.subplots(2, len(FAMILIES), figsize=(4.2 * len(FAMILIES), 7.4), sharex=True,
                             sharey=True)
    for col, fam in enumerate(FAMILIES):
        fr = [r for r in runs if r["cfg"].family == fam]
        floor = measurement_floor(fam, size) / a
        for row, (key, title) in enumerate(keys):
            ax = axes[row, col]
            xs = np.array([1.0, 30.0])
            ax.plot(xs, xs, color=INK2, lw=0.8, ls="--")
            ax.annotate("ξ = R", (1.3, 1.3 * 1.25), color=INK2, fontsize=8)
            for yline, lab in ((box, "image size"), (floor, f"measurement floor ({floor * a:.0f} px)")):
                ax.axhline(yline, color=INK2, lw=0.6, ls=":")
                ax.annotate(lab, (1.05, yline * (1.05 if lab == "image size" else 0.86)), color=INK2, fontsize=7)
            betas = []
            for obj, (color, marker, label) in METHOD.items():
                pts = []
                for r in sorted((r for r in fr if r["cfg"].objective == obj and r["cfg"].model == "hardrf"),
                                key=lambda r: (r["cfg"].receptive_field, r["cfg"].seed)):
                    s0 = r["cfg"].seed == 0       # the fit uses seed 0; other seeds are hollow markers
                    p = _plot_xi(ax, NUDGE[obj] * r["cfg"].receptive_field / a, r["s"], key, color, marker,
                                 a, filled=s0)
                    if p and s0:
                        pts.append(p)
                if len(pts) >= 3 and fam != "PENR":     # PENR: lowest point near the floor, no exponent
                    lx, ly = np.log(np.array(pts)).T
                    beta, logc = np.polyfit(lx, ly, 1)
                    xx = np.linspace(lx.min(), lx.max(), 20)
                    ax.plot(np.exp(xx), np.exp(logc + beta * xx), color=color, lw=1.0, alpha=0.7)
                    betas.append(f"β ({label}) = {beta:.2f}, {len(pts)} pts")
                for r in fr:
                    if r["cfg"].objective == obj and r["cfg"].model == "unet" and r["j"]:
                        x_u = NUDGE[obj] * r["j"]["R_eff_90"][r["j"]["fm_t"].index(0.5)] / a
                        _plot_xi(ax, x_u, r["s"], key, color, "*", a)
                ax.plot([], [], marker=marker, color=color, ls="none", label=f"hard-RF CNN, {label}")
                ax.plot([], [], marker="*", color=color, ls="none", label=f"U-Net ({label}), at its R_eff,90")
            if betas:
                ax.text(0.98, 0.03, "fit ξ = c·R^β\n" + "\n".join(betas), transform=ax.transAxes,
                        ha="right", va="bottom", fontsize=7, color=INK)
            ws = wien.get(fam, {}).get("samples", {})
            if ws.get(key) is not None:
                yw = ws[key] / a
                ax.axhline(yw, color=AQUA, lw=1.4, ls="-.")
                ax.annotate("Wiener" + (" (≥)" if ws[f"{key}_censored"] == "above" else
                                        " (≤)" if ws[f"{key}_censored"] == "below" else ""),
                            (8, yw * 1.06), color=INK, fontsize=8)
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlim(1, 30); ax.set_ylim(2, 40)
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(matplotlib.ticker.FixedLocator(TICKS))
                axis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
                axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            if not (key == "xi08" and fam not in HIGH):
                ax.set_title(f"{fam}, {title}", fontsize=10, loc="left")
            if key == "xi08" and fam not in HIGH:     # unused panel: key to the symbols, or a note
                for line in list(ax.lines) + list(ax.texts):
                    line.remove()
                ax.set_axis_off()
                txt = (KEY_TEXT if fam == "PEN" else
                       "The 0.8 threshold is not used for\nquasicrystals (position noise moves\nthem to the floor).\n\n"
                       "PENR: the R = 18 point (34 px) sits\njust above the 32 px floor, where the\n"
                       "calibration loses proportionality,\nso no exponent is fitted.")
                ax.text(0.02, 0.98, txt, transform=ax.transAxes, ha="left", va="top", fontsize=7.5, color=INK)
                ax.set_title("Marker conventions" if fam == "PEN" else "Penrose measurement limits",
                             fontsize=10, loc="left")
            if row == 1 and (fam in HIGH):
                ax.set_xlabel("R / a   (U-Net: R_eff,90 / a)")
            if row == 0 and fam not in HIGH:
                ax.set_xlabel("R / a   (U-Net: R_eff,90 / a)")
                ax.tick_params(labelbottom=True)
            if col == 0:
                ax.set_ylabel("ξ / a")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if any(r["cfg"].seed != 0 for r in runs):
        handles.append(matplotlib.lines.Line2D([], [], marker="o", color=BLUE, mfc=SURFACE, ls="none"))
        labels.append("hard-RF CNN, other seeds (not in the fit)")
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8)
    fig.suptitle(f"Coherence length of the samples against the receptive field ({size} px images)",
                 x=0.02, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / f"xi_vs_R_{size}.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Figures 2 and 3: R_eff and MSE relative to Wiener against the noise level
# ---------------------------------------------------------------------------------------------


def fig_against_t(runs, wien, size, field, ylabel, fname, wiener_key=None, logy=False, hline=None):
    fig, axes = plt.subplots(2, len(FAMILIES), figsize=(4.2 * len(FAMILIES), 6.6), sharex=True,
                             sharey=True)
    for col, fam in enumerate(FAMILIES):
        for row, obj in enumerate(("fm", "ddpm")):
            ax = axes[row, col]
            color, _, label = METHOD[obj]
            hr = sorted((r for r in runs if r["cfg"].family == fam and r["cfg"].objective == obj
                         and r["cfg"].model == "hardrf" and r["cfg"].seed == 0 and r["j"] and field in r["j"]),
                        key=lambda r: r["cfg"].receptive_field)
            shades = plt.get_cmap("Blues" if obj == "fm" else "Oranges")(np.linspace(0.35, 0.95, max(1, len(hr))))
            last_y = None                      # end labels: lift a label that would sit on the previous one
            for sh, r in zip(shades, hr):
                ax.plot(r["j"]["fm_t"], r["j"][field], color=sh, marker="o", ms=3)
                y = r["j"][field][-1]
                close = last_y is not None and (abs(np.log10(y / last_y)) < 0.06 if logy else abs(y - last_y) < 4)
                dy = 9 if close else 0
                ax.annotate(f"R = {r['cfg'].receptive_field}", (r["j"]["fm_t"][-1], y),
                            textcoords="offset points", xytext=(4, dy), fontsize=7, color=INK2)
                last_y = y
            for r in runs:
                if (r["cfg"].family == fam and r["cfg"].objective == obj and r["cfg"].model == "unet"
                        and r["j"] and field in r["j"]):
                    ax.plot(r["j"]["fm_t"], r["j"][field], color=INK, marker="*", ms=6, label="U-Net")
            w = wien.get(fam)
            if wiener_key and w:
                ax.plot(w["fm_t"], w[wiener_key], color=AQUA, ls="-.", label="Wiener (R_W)")
            if hline is not None:
                ax.axhline(hline, color=INK2, lw=0.8, ls="--")
            if logy:
                ax.set_yscale("log")
            ax.set_title(f"{fam}, {label}", fontsize=10, loc="left")
            if row == 1:
                ax.set_xlabel("t_FM (0 = pure noise, 1 = clean image)")
            if col == 0:
                ax.set_ylabel(ylabel)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(loc="best", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Figure 4: galleries coloured by local order
# ---------------------------------------------------------------------------------------------


def local_colour(points_px: np.ndarray, family: str, a: float) -> np.ndarray:
    """Cyclic value in [0, 1) per point: TR -> orientation of psi_6 (period 60 degrees);
    TF -> phase of the lattice along its first reciprocal vector (domain walls = jumps);
    PEN -> orientation of psi_10 over edge-length bonds (period 36 degrees; uniform in the data,
    whose orientation is fixed, so a colour change is a rotated domain)."""
    if family == "TF":
        frac = np.linalg.solve(P.TRIANGULAR_BASIS, (points_px / a).T).T
        return np.mod(frac[:, 0], 1.0)
    if family in ("PEN", "PENR"):       # bonds of length one edge point along multiples of 36 degrees: psi_10
        m, lo, hi = 10, 0.85 * P.PEN_EDGE * a, 1.15 * P.PEN_EDGE * a   # pattern units -> px; excludes 0.618 diagonals
    else:
        m, lo, hi = 6, 0.0, 1.3 * a
    tree = cKDTree(points_px)
    out = np.zeros(len(points_px))
    for i, nb in enumerate(tree.query_ball_point(points_px, hi)):
        d = points_px[[j for j in nb if j != i]] - points_px[i]
        d = d[np.hypot(d[:, 0], d[:, 1]) >= lo]
        if len(d):
            out[i] = np.angle(np.mean(np.exp(1j * m * np.arctan2(d[:, 1], d[:, 0])))) / (2 * np.pi)
    return np.mod(out, 1.0)


def fig_gallery(runs, size):
    from lro import data as DATA

    g = geometry(size)
    rows = []
    for fam in FAMILIES:
        items = [("data", np.asarray(DATA.load(fam, size, "val")[0]))]
        wnpy = RUNS_DIR / "wiener" / f"{fam}_{size}" / "samples"
        wfiles = sorted(wnpy.glob("*.npy")) if wnpy.exists() else []
        if wfiles:
            items.append(("Wiener", np.load(wfiles[0], mmap_mode="r")[0]))
        fm = sorted((r for r in runs if r["cfg"].family == fam and r["cfg"].objective == "fm"
                     and r["cfg"].seed == 0 and r["npy"]),
                    key=lambda r: (r["cfg"].model != "hardrf", r["cfg"].receptive_field or 999))
        for r in fm:
            name = f"R = {r['cfg'].receptive_field}" if r["cfg"].model == "hardrf" else "U-Net"
            items.append((name, np.load(r["npy"][-1], mmap_mode="r")[0]))
        rows.append((fam, items))
    ncol = max(len(it) for _, it in rows)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(2.3 * ncol, 2.7 * len(rows)), squeeze=False,
                             gridspec_kw={"hspace": 0.35})
    for i, (fam, items) in enumerate(rows):
        for j in range(ncol):
            ax = axes[i, j]
            ax.axis("off")
            if j >= len(items):
                continue
            name, img = items[j]
            pts = detect(R.from_uint8(np.asarray(img))).points
            ax.imshow(np.asarray(img), cmap="gray_r", vmin=0, vmax=255 * 4, extent=(0, size, size, 0))
            if len(pts):
                ax.scatter(pts[:, 0], pts[:, 1], c=local_colour(pts, fam, g.a_px), cmap="twilight",
                           vmin=0, vmax=1, s=7, linewidths=0.3, edgecolors=INK2)
            ax.set_title(f"{fam}, {name}", fontsize=8, loc="left")
    fig.suptitle("Points coloured by local order (TR: ψ6 orientation, TF: lattice phase, PEN and PENR: ψ10 orientation).\n"
                 "A change of colour marks a domain wall.", x=0.01, ha="left", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / f"gallery_{size}.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Figure 5: U-Net effective receptive field against the Wiener kernel width, every family
# ---------------------------------------------------------------------------------------------


def fig_unet_vs_wiener(runs, wien, size):
    """One point per (family, noise level): x = R_W,50 of the family's Wiener filter, y = R_eff,50 of
    the U-Net (flow matching, seed 0). Filled: high noise (t_FM <= 0.4), hollow: low noise (>= 0.6)."""
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    xs = np.array([2.0, 140.0])
    ax.plot(xs, xs, color=INK2, lw=0.8, ls="--")
    ax.annotate("R_eff = R_W", (24, 24 * 0.8), color=INK2, fontsize=8, rotation=40, ha="center", va="top")
    for fam in UNET_FAMILIES:
        u = [r for r in runs if r["cfg"].family == fam and r["cfg"].model == "unet"
             and r["cfg"].objective == "fm" and r["cfg"].seed == 0 and r["j"]]
        w = wien.get(fam, {})
        if not u or "R_W_50" not in w:
            continue
        j, c = u[0]["j"], FAM_COLOUR[fam]
        t, x, y = np.array(j["fm_t"]), np.array(w["R_W_50"], float), np.array(j["R_eff_50"], float)
        ax.plot(x, y, color=c, lw=1.0, alpha=0.6)
        ax.annotate("", xy=(x[-1], y[-1]), xytext=(x[-2], y[-2]),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=1.0, alpha=0.8))
        if fam == "RSA":
            ax.annotate("t = 0.1", (x[0], y[0]), textcoords="offset points", xytext=(6, -2), fontsize=7, color=INK2)
            ax.annotate("t = 0.9", (x[-1], y[-1]), textcoords="offset points", xytext=(6, -2), fontsize=7, color=INK2)
        hi, lo = t <= 0.5 + 1e-9, t > 0.5 + 1e-9
        ax.plot(x[hi], y[hi], "o", color=c, mec=SURFACE, mew=1.0, label=fam)
        ax.plot(x[lo], y[lo], "o", color=c, mfc=SURFACE, mew=1.2)
    ax.plot([], [], "o", color=INK2, ls="none", label="t = 0.1 to 0.5 (more noise)")
    ax.plot([], [], "o", color=INK2, mfc=SURFACE, ls="none", label="t = 0.6 to 0.9 (less noise)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(2, 140); ax.set_ylim(2, 140)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(matplotlib.ticker.FixedLocator([2, 4, 8, 16, 32, 64, 128]))
        axis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("R_W,50 of the family's Wiener filter (px)")
    ax.set_ylabel("R_eff,50 of the U-Net (px)")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    ax.set_title(f"U-Net against the Wiener filter, one curve per family ({size} px)", fontsize=10, loc="left")
    fig.text(0.01, 0.005, "R_eff,50 / R_W,50: side of the centred square holding 50 % of the |Jacobian| mass\n"
             "of the denoised centre pixel. U-Net trained with flow matching, seed 0; Jacobian averaged\n"
             "over 8 held-out images; arrows point from t = 0.1 to t = 0.9.", fontsize=6.5, color=INK2,
             ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / f"unet_vs_wiener_{size}.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--runs", default="*/config.json", help="glob under runs/ (smoke/*/config.json to test)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.size, args.runs)
    wien = wiener_summary(args.size)
    print(f"{len(runs)} runs: " + ", ".join(
        f"{r['cfg'].name}{'' if r['s'] else ' (no samples)'}{'' if r['j'] else ' (no jacobian)'}" for r in runs))
    fig_xi(runs, wien, args.size)
    fig_against_t(runs, wien, args.size, "R_eff_90", "R_eff,90 (px)", f"reff_{args.size}.png",
                  wiener_key="R_W_90")
    fig_against_t(runs, wien, args.size, "mse_ratio_to_wiener", "MSE network / MSE Wiener",
                  f"wiener_mse_{args.size}.png", logy=True, hline=1.0)
    fig_gallery(runs, args.size)
    fig_unet_vs_wiener(runs, wien, args.size)
    print("written", ", ".join(p.name for p in sorted(OUT.glob(f"*_{args.size}.png"))))


if __name__ == "__main__":
    main()

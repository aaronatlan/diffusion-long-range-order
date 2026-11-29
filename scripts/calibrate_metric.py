"""Calibration of the coherence length xi (metrics.py) and test of criteria P1-P6 (PLAN, point G1).

For each family F (TF, TR, FIB, PEN) at one image size, every ensemble below goes through the
real pipeline: points -> image (render, uint8 as in the datasets) -> detection -> coherences.

    ref_perf, ref_rsa      the two references that normalize r(L) (saved for the evaluation)
    perf                   independent perfect patterns                        (P4)
    jit<s>                 perfect patterns + Gaussian jitter s (in a)         (P4, guard curve)
    vac5, jit05_vac5       5 % random vacancies, with or without 0.05a jitter  (P4)
    rsa                    independent RSA                                     (P5)
    mosaic<D>              Voronoi mosaics of domain size D (in a)             (P1, P2, P3)

Criteria (PLAN section 2; "measured" = not censored):
    P1  xi strictly increasing with D (censored-below only at the start, censored-above only at
        the end of the sequence)
    P2  xi = alpha_F D within +-25 %, on the measured mosaics with D >= 16 px (least squares
        through the origin; needs at least 2 points). V0 also capped D at 64 px; V1 drops the cap
        because xi_0.8 measures larger domains, and censoring already handles the box limit.
Each criterion is tested for xi_1/2 (all families) and xi_0.8 (TF and TR, metrics.HIGH).
    P3  half-width of the 95 % bootstrap interval <= 15 % of xi, for the measured mosaics
    P4  perfect, jit0.05, vac5 and jit05_vac5 all censored from above
    P5  RSA censored from below. The plan said xi(RSA) <= 1.5a, but window sizes below ~4a are not
        usable (references too close, DECISIONS 2026-11-26), so "<= L_min" is what can be tested.
    P6  detection rate >= 99 % on the perfect patterns (true point matched within 0.25a)
Guard (DECISIONS 2026-11-27): s_raw(sigma) curve on the jitter ensembles; threshold = s_raw of
jit0.05. For FIB and PEN an ensemble above it gets "unreliable" next to its xi.

Outputs (results/calibration/): <F>_<size>.json/.npz (read by metrics.load_calibration),
summary_<size>.json (every ensemble), report_<size>.md (tables), profiles_<size>.png.

Usage: python scripts/calibrate_metric.py --size 128 [--n 256] [--seed 0] [--workers 16]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from lro import detect as D
from lro import metrics as M
from lro import patterns as P
from lro import render as R
from lro.config import geometry

FAMILIES = ("TF", "TR", "FIB", "PEN")       # default run (G1)
SEED_INDEX = FAMILIES + ("PENR",)           # later families appended: seeds of the others unchanged
JITTERS = (0.025, 0.05, 0.075, 0.1)
OUT = M.CALIB_DIR


def ensembles(size: int) -> list[tuple[str, str, float, float]]:
    """(name, generator family, jitter in a, extra) for one family; extra = D or vacancy rate."""
    e = [("ref_perf", "F", 0, 0), ("ref_rsa", "RSA", 0, 0), ("perf", "F", 0, 0)]
    e += [(f"jit{s:g}", "F", s, 0) for s in JITTERS]
    e += [("vac5", "F", 0, 0.05), ("jit05_vac5", "F", 0.05, 0.05), ("rsa", "RSA", 0, 0)]
    e += [(f"mosaic{d:g}", "MOS", 0, d) for d in geometry(size).calib_domains_a]
    return e


def one_image(job):
    """Everything we need from one image. Pure function of its arguments (seeded)."""
    family, size, kind, jitter, extra, seed = job
    rng = np.random.default_rng(seed)
    a = geometry(size).a_px
    box = size / a
    if kind == "RSA":
        pts = P.sample("RSA", rng, box)
    elif kind == "MOS":
        pts = P.mosaic(family, rng, box, extra)
    else:
        pts = P.sample(family, rng, box)
        if extra:                                   # vacancies
            pts = pts[rng.random(len(pts)) >= extra]
    if jitter:
        pts = pts + jitter * rng.standard_normal(pts.shape)
    img = R.from_uint8(R.to_uint8(R.render(pts, size)))
    found = D.detect(img).points
    c = M.image_coherence(found, size, family)
    coh = {L: float(np.nanmean(v)) if np.any(np.isfinite(v)) else np.nan for L, v in c.items()}
    res = M.mode_residuals(found, size, family)
    # detection: true points whose centre is at least 1 px inside the image
    true_px = pts * a
    inner = np.all((true_px >= 1) & (true_px < size - 1), axis=1)
    ti, _ = D.match(true_px[inner], found, 0.25 * a)
    return coh, res.astype(np.float32), int(inner.sum()), len(ti), len(found)


def run_ensemble(pool, family, size, ens_idx, spec, n, seed):
    name, kind, jitter, extra = spec
    kind = {"F": "F", "RSA": "RSA", "MOS": "MOS"}[kind]
    jobs = [(family, size, kind, jitter, extra,
             np.random.SeedSequence([seed, size, SEED_INDEX.index(family), ens_idx, i]))
            for i in range(n)]
    out = list(pool.map(one_image, jobs, chunksize=4))
    ws = geometry(size).window_sizes
    prof = M.Profile(family, size, ws, {L: np.array([o[0][L] for o in out]) for L in ws})
    s = M.s_raw(np.concatenate([o[1] for o in out]))
    det = sum(o[3] for o in out) / max(1, sum(o[2] for o in out))
    return prof, s, det


def fmt_xi(x: dict) -> str:
    if x["censored"] == "above":
        return f"≥ {x['xi']:.0f}"
    if x["censored"] == "below":
        return f"≤ {x['xi']:.0f}"
    return f"{x['xi']:.0f} [{x['ci'][0]:.0f}, {x['ci'][1]:.0f}]"


def criteria(fam: str, size: int, res: dict, key: str | None = None) -> dict:
    """P1-P6 for xi_1/2 (key None: top-level fields) or for xi_0.8 (key "xi08")."""
    a = geometry(size).a_px
    get = (lambda v: v) if key is None else (lambda v: v[key])
    mos = [(float(k[6:]), get(v)) for k, v in res.items() if k.startswith("mosaic")]
    mos.sort()
    cens = [v["censored"] for _, v in mos]
    xis = [v["xi"] for _, v in mos]
    # P1
    ok1 = True
    for i in range(1, len(mos)):
        c0, c1 = cens[i - 1], cens[i]
        if c1 == "below" and c0 != "below":
            ok1 = False
        if c0 == "above" and c1 != "above":
            ok1 = False
        if c0 == "" and c1 == "" and not xis[i] > xis[i - 1]:
            ok1 = False
    if all(c == "above" for c in cens) or all(c == "below" for c in cens):
        ok1 = False
    # P2
    pts = [(d * a, v["xi"]) for d, v in mos if d * a >= 16 and v["censored"] == ""]
    n_cens = sum(1 for d, v in mos if d * a >= 16 and v["censored"])
    if len(pts) >= 2:
        Ds, Xs = np.array(pts).T
        alpha = float(np.sum(Ds * Xs) / np.sum(Ds ** 2))
        dev = float(np.max(np.abs(Xs / (alpha * Ds) - 1)))
        ok2 = dev <= 0.25
    else:
        alpha, dev, ok2 = np.nan, np.nan, False
    # P3
    hw = [(v["ci"][1] - v["ci"][0]) / 2 / v["xi"] for _, v in mos if v["censored"] == ""]
    ok3 = bool(hw) and max(hw) <= 0.15
    # P4, P5, P6
    ok4 = all(get(res[k])["censored"] == "above" for k in ("perf", "jit0.05", "vac5", "jit05_vac5"))
    ok5 = get(res["rsa"])["censored"] == "below"
    ok6 = res["perf"]["detection"] >= 0.99
    return {"P1": ok1, "P2": ok2, "alpha": alpha, "P2_max_dev": dev, "P2_n_measured": len(pts),
            "P2_n_censored": n_cens, "P3": ok3, "P3_max_halfwidth": max(hw) if hw else np.nan,
            "P4": ok4, "P5": ok5, "P6": ok6, "detection_perf": res["perf"]["detection"]}


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       cwd=Path(__file__).parent).strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--n", type=int, default=256, help="images per ensemble (as for one model)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--families", default=",".join(FAMILIES))
    args = ap.parse_args()
    size, g = args.size, geometry(args.size)
    fams = args.families.split(",")
    t0 = time.time()
    summary = {"size": size, "n": args.n, "seed": args.seed, "n_boot": args.n_boot,
               "metric_version": M.METRIC_VERSION, "git_hash": git_hash(), "families": {}}
    figdata = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for fam in fams:
            specs = ensembles(size)
            profs, s_raws, dets = {}, {}, {}
            for i, spec in enumerate(specs):
                profs[spec[0]], s_raws[spec[0]], dets[spec[0]] = run_ensemble(
                    pool, fam, size, i, spec, args.n, args.seed)
            perf, rsa = profs["ref_perf"], profs["ref_rsa"]
            curve_sigma = [0.0] + list(JITTERS)
            curve_s = [s_raws["perf"]] + [s_raws[f"jit{s:g}"] for s in JITTERS]
            meta = {"n_images": args.n, "seed": args.seed, "git_hash": summary["git_hash"],
                    "curve_sigma_a": curve_sigma, "curve_s_raw": curve_s,
                    "s_raw_threshold": s_raws[f"jit{M.SIGMA_LOC_MAX_A:g}"],
                    "detection_perf": dets["perf"]}
            M.save_calibration(fam, size, perf, rsa, meta)
            res = {}
            for name, prof in profs.items():
                if name.startswith("ref_"):
                    continue
                x = M.coherence_length(prof, perf, rsa, n_boot=args.n_boot, seed=args.seed)
                sig, sc, unrel = M.precision_flag(fam, s_raws[name], meta)
                res[name] = {"xi": x.xi, "censored": x.censored, "ci": list(x.ci),
                             "r": x.r.tolist(), "s_raw": s_raws[name], "sigma_loc_a": sig,
                             "sigma_loc_censored": sc, "unreliable": unrel,
                             "detection": dets[name]}
                if M.HIGH in M.levels_for(fam):
                    x8 = M.coherence_length(prof, perf, rsa, n_boot=args.n_boot, seed=args.seed,
                                            level=M.HIGH)
                    res[name]["xi08"] = {"xi": x8.xi, "censored": x8.censored, "ci": list(x8.ci)}
            usable = [int(L) for L, u in zip(g.window_sizes, M.usable_windows(perf, rsa)) if u]
            summary["families"][fam] = {"ensembles": res, "criteria": criteria(fam, size, res),
                                        "usable_windows": usable}
            if M.HIGH in M.levels_for(fam):
                summary["families"][fam]["criteria08"] = criteria(fam, size, res, "xi08")
            figdata[fam] = (usable, res)
            print(f"{fam} done ({time.time() - t0:.0f} s)", flush=True)
    summary["seconds"] = round(time.time() - t0)
    # a run on other families than the default one (PENR, W2b) gets its own files, so that the
    # G1 summary of the four main families is never overwritten
    tag = f"{size}" if tuple(fams) == FAMILIES else f"{size}_{'-'.join(fams)}"
    (OUT / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2))
    report = make_report(summary)
    (OUT / f"report_{tag}.md").write_text(report)
    make_figure(figdata, tag)
    print(report)


def make_report(s: dict) -> str:
    fams = list(s["families"])
    size = s["size"]
    a = geometry(size).a_px
    lines = [f"### Calibration {size}×{size} (metric {s['metric_version']}, n = {s['n']} images "
             f"par ensemble, seed {s['seed']}, {s['seconds']} s)", "",
             "ξ en px (a = 6 px), IC 95 % bootstrap entre crochets ; ≥ / ≤ = censuré. "
             "† = ξ marqué non fiable par le garde-fou (FIB, PEN).", "",
             "| Ensemble | " + " | ".join(fams) + " |", "|---|" + "---|" * len(fams)]
    names = list(s["families"][fams[0]]["ensembles"])
    for n in names:
        cells = []
        for f in fams:
            e = s["families"][f]["ensembles"][n]
            cells.append(fmt_xi(e) + (" †" if e["unreliable"] else ""))
        label = n
        if n.startswith("mosaic"):
            d = float(n[6:])
            label = f"mosaïque D = {d:g}a ({d * a:.0f} px)"
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "| Fenêtres utilisables (px) | " + " | ".join(
        ", ".join(map(str, s["families"][f]["usable_windows"])) for f in fams) + " |",
        "|---|" + "---|" * len(fams)]
    lines += ["", "**Garde-fou :** σ_loc estimé (en a) par inversion de la courbe s_raw(σ).", "",
              "| Ensemble | " + " | ".join(fams) + " |", "|---|" + "---|" * len(fams)]
    for n in names:
        cells = []
        for f in fams:
            e = s["families"][f]["ensembles"][n]
            pre = {"above": "≥ ", "below": "≤ ", "": ""}[e["sigma_loc_censored"]]
            cells.append(f"{pre}{e['sigma_loc_a']:.3f}")
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    hf = [f for f in fams if "criteria08" in s["families"][f]]
    if hf:
        lines += ["", f"**ξ au seuil {M.HIGH} (V1, TF et TR) :**", "",
                  "| Ensemble | " + " | ".join(hf) + " |", "|---|" + "---|" * len(hf)]
        for n in names:
            lines.append(f"| {n} | " + " | ".join(fmt_xi(s["families"][f]["ensembles"][n]["xi08"])
                                                  for f in hf) + " |")
    lines += ["", "**Critères, ξ au seuil 1/2 :**", "", "| | " + " | ".join(fams) + " |",
              "|---|" + "---|" * len(fams)]
    ok = lambda b: "✓" if b else "✗"
    rows = [
        ("P1 ξ croissant en D", lambda c: ok(c["P1"])),
        ("P2 ξ = α·D à ±25 % (D ≥ 16 px)",
         lambda c: f"{ok(c['P2'])} α = {c['alpha']:.2f}, écart max {100 * c['P2_max_dev']:.0f} %, "
                   f"{c['P2_n_measured']} pts (+{c['P2_n_censored']} censurés)"
         if c["P2_n_measured"] >= 2 else f"✗ {c['P2_n_measured']} pt mesuré"),
        ("P3 demi-largeur IC ≤ 15 %",
         lambda c: f"{ok(c['P3'])} max {100 * c['P3_max_halfwidth']:.0f} %"),
        ("P4 parfait, jitter 0,05a, 5 % lacunes censurés", lambda c: ok(c["P4"])),
        ("P5 RSA ≤ L_min", lambda c: ok(c["P5"])),
        ("P6 détection ≥ 99 %", lambda c: f"{ok(c['P6'])} {100 * c['detection_perf']:.2f} %"),
    ]
    for label, fn in rows:
        lines.append(f"| {label} | " + " | ".join(fn(s["families"][f]["criteria"]) for f in fams) + " |")
    if hf:
        lines += ["", f"**Critères, ξ au seuil {M.HIGH} :**", "", "| | " + " | ".join(hf) + " |",
                  "|---|" + "---|" * len(hf)]
        for label, fn in rows:
            lines.append(f"| {label} | " + " | ".join(fn(s["families"][f]["criteria08"]) for f in hf) + " |")
    return "\n".join(lines) + "\n"


def make_figure(figdata: dict, tag) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(figdata), figsize=(4 * len(figdata), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (fam, (ws, res)) in zip(axes, figdata.items()):
        mos = sorted((float(k[6:]), v) for k, v in res.items() if k.startswith("mosaic"))
        cmap = plt.get_cmap("viridis")
        for i, (d, v) in enumerate(mos):
            ax.plot(ws, v["r"], "o-", ms=3, color=cmap(i / max(1, len(mos) - 1)), label=f"D = {d:g}a")
        ax.plot(ws, res["perf"]["r"], "k--", lw=1, label="parfait")
        ax.plot(ws, res["rsa"]["r"], "k:", lw=1, label="RSA")
        ax.axhline(M.HALF, color="grey", lw=0.5)
        if M.HIGH in M.levels_for(fam):
            ax.axhline(M.HIGH, color="grey", lw=0.5, ls="--")
        ax.set_xscale("log"); ax.set_xlabel("L (px)"); ax.set_title(fam)
    axes[0].set_ylabel("r(L)")
    axes[-1].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / f"profiles_{tag}.png", dpi=110)


if __name__ == "__main__":
    main()

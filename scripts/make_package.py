"""Build the results package used by notebooks/deliverable.ipynb (dist/lro_results.zip, ~100 MB).

The trained weights and samples are too big for git, so the notebook downloads this zip from Google Drive
(gdown) and unpacks it. The zip mirrors the repo layout, so the code finds everything with its
usual paths (src/lro/..., results/, runs/, data/processed/):

  src/lro/**.py, scripts/make_figures.py,
  scripts/figure_trajectory.py, scripts/figure_xi_writeup.py  code (measurement, models, figures)
  results/                                       calibration, Wiener spectra, summaries, figures
  runs/<run>/config.json, log.csv,
       samples/*.json, jacobian_ema*.{json,npz}  everything the figures and tables are made from
  runs/<run>/samples/<stem>_first64.npy          the first 64 of the 256 evaluated samples
  runs/wiener/<fam>_128/samples/*_first64.npy    same for the Wiener sampler
  data/processed/128/<fam>_val.npy               first 64 held-out images (reference counts)
  runs/<run>/ema_30000.pt for WEIGHTS            to draw new samples in the notebook

Usage: python scripts/make_package.py   (then upload dist/lro_results.zip to Drive)
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist" / "lro_results.zip"
N_KEEP = 64
WEIGHTS = ("TR_hrf18_fm-v_128_s0", "TR_hrf34_fm-v_128_s0", "TR_hrf66_fm-v_128_s0",
           "TR_unet_fm-v_128_s0", "PEN_hrf18_fm-v_128_s0", "PENR_hrf18_fm-v_128_s0")


def add_npy_head(z: zipfile.ZipFile, src: Path, arcname: str, n: int = N_KEEP) -> None:
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(np.load(src, mmap_mode="r")[:n]))
    z.writestr(arcname, buf.getvalue())


def main():
    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        def add(p: Path):
            z.write(p, p.relative_to(ROOT).as_posix())

        for p in sorted((ROOT / "src" / "lro").rglob("*.py")):
            add(p)
        add(ROOT / "scripts" / "make_figures.py")
        add(ROOT / "scripts" / "figure_trajectory.py")
        add(ROOT / "scripts" / "figure_xi_writeup.py")
        add(ROOT / "pyproject.toml")
        for p in sorted((ROOT / "results").rglob("*")):
            if p.is_file() and not any(part.startswith("architecture_codex_") for part in p.parts):
                add(p)
        for run in sorted(p.parent for p in (ROOT / "runs").glob("*/config.json")):
            for name in ("config.json", "log.csv"):
                if (run / name).exists():
                    add(run / name)
            for p in sorted(run.glob("jacobian_ema*")):
                if p.suffix in (".json", ".npz"):
                    add(p)
            for p in sorted((run / "samples").glob("*.json")):
                add(p)
            for p in sorted((run / "samples").glob("*.npy")):
                add_npy_head(z, p, (p.relative_to(ROOT).parent / f"{p.stem}_first{N_KEEP}.npy").as_posix())
            if run.name in WEIGHTS:
                add(run / "ema_30000.pt")
        for p in sorted((ROOT / "runs" / "wiener").glob("*_128/samples/*.npy")):
            add_npy_head(z, p, (p.relative_to(ROOT).parent / f"{p.stem}_first{N_KEEP}.npy").as_posix())
        for p in sorted((ROOT / "data" / "processed" / "128").glob("*_val.npy")):
            add_npy_head(z, p, p.relative_to(ROOT).as_posix())
            add(p.with_suffix(".json"))
    print(f"{OUT.relative_to(ROOT)}: {OUT.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()

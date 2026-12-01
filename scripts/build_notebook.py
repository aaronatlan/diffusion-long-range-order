"""Write notebooks/deliverable.ipynb (the project notebook) from the cells below.

Keeping the notebook as code makes it diffable. This script writes it without outputs; the copy in
the repo is the executed one (outputs visible without running anything), made by unpacking
dist/lro_results.zip (scripts/make_package.py) into a scratch directory, copying the notebook into
its notebooks/ folder, running
    jupyter nbconvert --to notebook --execute deliverable.ipynb --output executed.ipynb
there (about 90 s on a laptop CPU), clearing the output of the setup cell (local path), saving it
back as notebooks/deliverable.ipynb, and exporting the HTML backup with
    jupyter nbconvert --to html notebooks/deliverable.ipynb
Usage: python scripts/build_notebook.py
"""
from pathlib import Path
import hashlib

import nbformat as nbf

OUT = Path(__file__).resolve().parents[1] / "notebooks" / "deliverable.ipynb"
cells = []
PACKAGE = OUT.parents[1] / "dist" / "lro_results.zip"
PACKAGE_SHA256 = hashlib.sha256(PACKAGE.read_bytes()).hexdigest()
PACKAGE_MB = round(PACKAGE.stat().st_size / 1e6)

FIG_DIR = Path(__file__).resolve().parents[1] / "results" / "figures"

def md(s):
    """Use saved image outputs for diagrams, including in Colab without execution."""
    import base64
    import re
    text = s.strip("\n").replace("~127 MB", f"~{PACKAGE_MB} MB")
    image_pattern = r"!\[([^\]]*)\]\(attachment:([\w.-]+\.png)\)"
    cursor = 0
    for match in re.finditer(image_pattern, text):
        prefix = text[cursor:match.start()].strip()
        if prefix:
            cells.append(nbf.v4.new_markdown_cell(prefix))
        caption, name = match.groups()
        png = (FIG_DIR / name).read_bytes()
        cell = nbf.v4.new_code_cell(
            "from IPython.display import Image, display\n"
            f"display(Image(filename=str(ROOT / 'results' / 'figures' / {name!r})))",
            metadata={"colab": {"base_uri": "https://localhost:8080/"}},
        )
        cell.outputs = [nbf.v4.new_output("display_data", data={
            "image/png": base64.b64encode(png).decode(),
            "text/plain": caption,
        })]
        cells.append(cell)
        cursor = match.end()
    suffix = text[cursor:].strip()
    if suffix:
        cells.append(nbf.v4.new_markdown_cell(suffix))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n").replace("__PACKAGE_SHA256__", PACKAGE_SHA256)))

md(r"""
# Can a local denoiser draw a perfect crystal?

*MIT 6.7960 Deep Learning, Fall 2026. Aaron Atlan.*

This notebook is the interactive half of my project, and the place for the details the short write-up leaves out: every number, the run list, definitions and limitations. (If you are reading the HTML export, it holds the saved outputs; the runnable version is on Colab: https://colab.research.google.com/drive/1ZvGjE2E-g9PLq0QQoWvTcxW3_AVVl66x)

It downloads a ~127 MB package with my code, the trained-model outputs and a few model weights. It introduces the datasets and the coherence length $\xi$, then checks the measurement on patterns where the answer is known. It also checks that the CNN cannot see past its receptive field $R$. The remaining cells re-measure $\xi$ on saved samples, rebuild the main figures and let you draw new samples from trained models. An optional section trains a tiny model from scratch.

Everything runs on a CPU runtime. A GPU runtime only makes the sampling cells faster. The full experiment (45 models, about 30k steps each, 128×128 images) ran on MIT's Engaging cluster, so it isn't re-run here.

**The question in one paragraph.** Diffusion models that generalize seem to rely on *local* denoisers, which mostly look at a patch around each pixel. I use two papers as motivating hypotheses.

[Kamb & Ganguli (ICML 2025)](https://proceedings.mlr.press/v267/kamb25a.html) relate it to the architecture: a finite receptive field plus translation equivariance, which leads to patch-mosaic-like samples.

[Lukoianov et al. (NeurIPS 2025)](https://papers.nips.cc/paper_files/paper/2025/hash/88ad9774ffcb7a272457e9396f793a07-Abstract-Conference.html) relate it to the data: trained networks show locality patterns similar to the optimal linear denoiser, whose width is set by pixel correlations.

I don't test either paper's full theory. On crystals, where order doesn't decay with distance, the two pictures make different predictions, so I train denoisers with a controlled receptive field on crystal images and measure how far order reaches in what they generate.
""")

code(r"""
# Setup: find or download the results package, then make its code importable.
# If you run this from a clone of the repo (or from an unpacked package), nothing is downloaded.
import os, sys, zipfile, pathlib, time, hashlib

FILE_ID = "1nIfyAfNPo0ZQ7kMnIYc-1fhrn3STZhqz"   # Google Drive id of lro_results.zip (shared "anyone with the link")

PACKAGE_SHA256 = "__PACKAGE_SHA256__"

def find_root():
    for cand in (pathlib.Path.cwd(), pathlib.Path.cwd().parent, pathlib.Path("/content/lro")):
        if (cand / "src" / "lro").exists() and (cand / "results" / "calibration").exists():
            if cand.resolve() == pathlib.Path("/content/lro"):
                stamp = cand / ".package_sha256"
                if not stamp.exists() or stamp.read_text().strip() != PACKAGE_SHA256:
                    continue
            return cand
    return None

ROOT = find_root()
if ROOT is None:
    import gdown
    ROOT = pathlib.Path("/content/lro"); ROOT.mkdir(parents=True, exist_ok=True)
    zpath = ROOT / "lro_results.zip"
    gdown.download(id=FILE_ID, output=str(zpath), quiet=False)
    if hashlib.sha256(zpath.read_bytes()).hexdigest() != PACKAGE_SHA256:
        raise RuntimeError("The Drive results package does not match this notebook. "
                           "Upload the matching lro_results.zip version and rerun setup.")
    zipfile.ZipFile(zpath).extractall(ROOT)
    (ROOT / ".package_sha256").write_text(PACKAGE_SHA256)
os.chdir(ROOT)
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
print("working in", ROOT)
""")

code(r"""
import json, glob, inspect, warnings
warnings.filterwarnings("ignore", category=UserWarning)
import numpy as np
import torch
import make_figures as F          # my figure script (it switches matplotlib to a file backend...)
%matplotlib inline
import matplotlib.pyplot as plt   # (...so switch back to inline plots here)
from IPython.display import Image, display, Markdown

from lro import patterns as P, render as R, metrics as M, evaluation as E
from lro import objectives as O, samplers as SA
from lro.detect import detect
from lro.config import RunCfg, geometry
from lro.models import build

F.OUT = ROOT / "notebook_figures"; F.OUT.mkdir(exist_ok=True)   # don't overwrite the repo's figures
SIZE, A = 128, geometry(128).a_px                                 # image side and lattice spacing (px)
print(f"images {SIZE}x{SIZE} px, lattice spacing a = {A:g} px, so the image is {SIZE / A:.1f} a wide")
""")

md(r"""
## 1. The data

Every image is a set of points drawn as small Gaussian spots ($\sigma = 1$ px). $a = 6$ px is the spacing of the triangular lattice, and it also fixes the density of the other families (so it isn't every family's nearest-neighbour distance). Each point pattern is shifted by a random translation, which discourages any dependence on absolute position (lecture 4). The CNN starts with a 2×2 pixel-unshuffle, so it is equivariant to translations by an even number of pixels, away from the image borders. The families:

| family | what it is | why it's here |
|---|---|---|
| **TF** | triangular lattice, fixed orientation | perfect long-range order; the average spectrum of the dataset has sharp Bragg peaks (sharp peaks of the Fourier transform) at fixed positions |
| **TR** | same lattice, random orientation per image | same local look, but the average spectrum is a ring, because the orientation varies from image to image |
| **PEN** | Penrose tiling vertices, fixed orientation | quasicrystal: ordered, but with no repeating spatial period |
| **PENR** | Penrose, random orientation | added after the first results, to test the role of orientation directly |
| **RSA** | random sequential adsorption | locally dense but no long-range order (the "zero" of the measurement) |
| **MTF** | mosaic of TF domains of mean size 32 px | positive control: known mean domain size; its reference $\xi$ is measured on the data |

Below, one example of each family, with the points coloured by local orientation (for TR and PENR) or local lattice phase (for TF). A colour change means a domain wall.
""")

code(r"""
rng = np.random.default_rng(3)
box = SIZE / A
fams = ["TF", "TR", "PEN", "PENR", "RSA", "MTF"]
fig, axes = plt.subplots(1, 6, figsize=(16, 3))
for ax, fam in zip(axes, fams):
    img = R.render(P.sample(fam, rng, box), SIZE)
    pts = detect(img).points
    colour_fam = {"MTF": "TF", "PENR": "PEN"}.get(fam, fam)
    ax.imshow(img, cmap="gray_r", vmin=0, vmax=4, extent=(0, SIZE, SIZE, 0))
    if fam != "RSA":
        ax.scatter(pts[:, 0], pts[:, 1], c=F.local_colour(pts, colour_fam, A),
                   cmap="twilight_shifted", vmin=0, vmax=1, s=6, linewidths=0)
    ax.set_title(f"{fam}  ({len(pts)} points)", fontsize=9); ax.axis("off")
plt.tight_layout(); plt.show()
""")

md(r"""
## 2. Measuring how far order reaches: the coherence length $\xi$

**What.** For a window of side $L$ placed in the image, I take the points $r_j$ inside it and ask how well one single plane wave fits them:

$$C(L) = \max_{k \text{ near } k_0} \frac{\left|\sum_j w_j\, e^{2\pi i\, k\cdot r_j}\right|}{\sum_j w_j},$$

where $w_j$ is a Hann taper (so points at the window's edge count less) and the max runs over wavevectors in a ring around the strongest Bragg peak $k_0$ of the family. A perfect crystal gives $C \approx 1$ at every $L$. A mosaic of domains with independent orientations or offsets gives a high $C$ for windows smaller than a domain and a low $C$ for bigger ones.

**How.** I normalize between a perfect pattern and RSA, $r(L) = \frac{C - C_\text{RSA}}{C_\text{perf} - C_\text{RSA}}$, and define $\xi$ as the window size where $r$ crosses $1/2$ (and 0.8 for the lattices, because at 1/2 a TF mosaic already saturates the image for fairly small domains). Confidence intervals come from bootstrapping over images. If $r$ never crosses inside the usable windows, $\xi$ is reported as censored ("$\ge 128$" or "$\le$ floor").

**Why trust it.** Before training any model I calibrated it on mosaics of perfect domains of known size $D$. The conversion from $\xi$ to a domain size depends on the family and the threshold. At the 1/2 threshold, the fitted factors $\xi \approx \alpha D$ are $\alpha = 1.87$ (TR), 4.1 (TF), 4.1 (PEN) and 1.95 (PENR), so equal $\xi$ in two families doesn't mean equal domains. The 0.8 threshold is calibrated separately. MTF is measured with TF's calibration, and RSA, which has no order, gets no $\xi$. The smallest usable window, which is the measurement floor, is 24 px for the lattices and 32 px for Penrose. The cell below redoes a small version of the TR calibration. The core function is short:
""")

code(r"""
print(inspect.getsource(M.window_coherence))
""")

code(r"""
# Calibration check (small version: 32 images per D, the real calibration used 256).
# Mosaics of TR domains of mean size D, passed through the whole pipeline: points -> image -> detection -> xi.
perf, rsa, meta = M.load_calibration("TR", SIZE)
rng = np.random.default_rng(0)
rows = []
t0 = time.time()
for D_a in (3, 4, 5, 6):
    imgs = np.stack([R.render(P.mosaic("TR", rng, box, D_a), SIZE) for _ in range(32)])
    pts = [detect(im).points for im in imgs]
    xr = M.coherence_length(M.profile_from_points(pts, SIZE, "TR"), perf, rsa, n_boot=200, seed=0)
    rows.append((D_a * A, xr.xi, xr.ci, xr.censored))
for D, xi, ci, cens in rows:
    print(f"D = {D:4.0f} px   xi_1/2 = {xi:6.1f} px  [{ci[0]:.0f}, {ci[1]:.0f}]  {cens or ''}   xi / D = {xi / D:.2f}")
print(f"({time.time() - t0:.0f} s)  For TR, xi_1/2 / D is 1.7 to 1.9 here (1.87 in the full calibration with 256 images):")
print("a TR sample with xi of about 2R looks like a mosaic of domains of size R.")
""")

md(r"""
## 3. The instrument: a CNN that provably can't see past $R$

The denoiser that matters most here is a CNN with an **exact** receptive field $R = 4 n_s + 2$ px. It starts with a lossless 2×2 pixel-unshuffle, followed by 32 residual blocks.

The first $n_s$ blocks use 3×3 convolutions, the rest 1×1. Stacked 3×3 kernels see 3, 5, 7, ... pixels of the half-resolution grid (lecture 4). After the 2×2 unshuffle, each one adds 4 image pixels, hence $R = 4n_s + 2$. Depth and width are fixed, but the **parameter count grows with $R$**, because the extra 3×3 kernels have more weights than the 1×1 ones (next cell). This confounds receptive field with capacity in the $\xi(R)$ sweep. It does not affect comparisons between families at the same $R$, which use identical networks.

Normalization is a per-pixel LayerNorm. GroupNorm averages over all spatial positions (lecture 8), which would let every pixel influence every other one. BatchNorm also does this during training, but uses fixed running statistics at evaluation by default. The noise level enters through FiLM (a per-channel scale and shift), which is the same for every pixel.

The two diagrams below are drawn from the code (`src/lro/models/hardrf.py` and `unet.py`; figures by `scripts/figure_architecture.py`).

**The CNN.**

**The top diagram** draws tensors as $C \times H \times W$ slabs. The orange square on the noisy input marks the $34 \times 34$ window that the marked output pixel depends on.

**Panel 1** shows one residual block. One shared time embedding goes to all blocks, and each block turns it into its own $\gamma_i(s), \beta_i(s)$, the same at every pixel.

The images show one denoising step of a held-out TR image at $t = 0.5$, not a generated sample: the network predicts $\hat v$, displayed as $\hat x_0 = x_t + (1 - t)\hat v$.

![the hard-receptive-field CNN](attachment:architecture_cnn.png)

**The reference U-Net.** Every ResBlock contains a GroupNorm, which averages over all positions, so the whole network is global (pink).

![the reference U-Net](attachment:architecture_unet.png)

The first cell prints the parameter counts. The second checks locality on a trained model ($R = 34$): changing a pixel just outside the window leaves the output at the centre identical *bit for bit*, while changing one just inside does not.
""")

code(r"""
for n_s in (2, 4, 8, 16, 32):
    c_ = RunCfg(family="TR", size=SIZE, objective="fm", pred="v", model="hardrf", n_s=n_s)
    print(f"R = {c_.receptive_field:3d} px: {sum(p.numel() for p in build(c_).parameters()) / 1e6:.2f} M parameters")
c_ = RunCfg(family="TR", size=SIZE, objective="fm", pred="v", model="unet")
print(f"U-Net: {sum(p.numel() for p in build(c_).parameters()) / 1e6:.2f} M parameters")
""")

code(r"""
cfg = RunCfg.load("runs/TR_hrf34_fm-v_128_s0/config.json")
net = build(cfg).eval()
net.load_state_dict(torch.load("runs/TR_hrf34_fm-v_128_s0/ema_30000.pt", map_location="cpu", weights_only=False)["ema"])
R_px = cfg.receptive_field
x = torch.randn(1, 1, SIZE, SIZE)
s = torch.tensor([0.5])
c = SIZE // 2                                   # look at the output pixel (c, c)
# the window of output pixel c covers input pixels [lo, hi] (pixel unshuffle pairs 2c, 2c+1)
inner = c // 2; lo, hi = 2 * (inner - (R_px - 2) // 4), 2 * (inner + (R_px - 2) // 4) + 1
with torch.no_grad():
    y0 = net(x, s)[0, 0, c, c]
    for col, where in ((hi + 1, "just outside"), (hi, "just inside")):
        x2 = x.clone(); x2[0, 0, c, col] += 10.0
        y = net(x2, s)[0, 0, c, c]
        print(f"R = {R_px} px, perturb column {col} ({where} the window [{lo}, {hi}]): "
              f"output changes by {abs(float(y - y0)):.3g}")
""")

md(r"""
As a global reference I also train a **U-Net**. It is a different instrument, not the same CNN with a bigger $R$: it has 6.6M parameters, works at several scales, and uses self-attention and GroupNorm, all of which make it global. Both are trained with **flow matching** (straight path $x_t = (1-t)z + t x$ from noise $z$ at $t = 0$ to data $x$ at $t = 1$, network predicts $v = x - z$, Heun sampler with 50 steps) and with **DDPM** (noise prediction, ancestral sampler), as in lecture 16. Each model trains for 30k steps on 20k images.

**What was run.** Not every combination was trained:

| | TR | TF | PEN | PENR | MTF | RSA |
|---|---|---|---|---|---|---|
| CNN, $R$ (px) | 10, 18, 34, 66, 130 | 10, 18, 34, 66 | 18, 34, 66, 130 | 18, 34, 66 | 130 | none |
| U-Net | yes | yes | yes | yes | yes | yes |
| methods | FM + DDPM | FM + DDPM | FM + DDPM | FM only | FM only | FM only |
| seeds | 0; plus 1, 2 for FM at $R$ = 18, 34, 66 | 0 | 0 | 0 | 0 | 0 |

## 4. Result 1: with a hard receptive field, a random orientation keeps order short

Each trained model generated 256 images, and their $\xi$ was measured with the same code as above. The package holds the first 64 images of each run. The next cell re-measures three runs from those 64 images and compares with the official 256-image values (small differences are expected from the smaller sample).
""")

code(r"""
def stored(run):
    return json.load(open(sorted(glob.glob(f"runs/{run}/samples/*.json"))[-1]))

t0 = time.time()
for run in ("TR_hrf18_fm-v_128_s0", "TR_hrf66_fm-v_128_s0", "PENR_hrf34_fm-v_128_s0"):
    u8 = np.load(sorted(glob.glob(f"runs/{run}/samples/*.npy"))[-1])[:64]
    out = E.evaluate(u8, run.split("_")[0], SIZE, n_boot=200)
    ref = stored(run)
    print(f"{run:26s} xi_1/2 = {out['xi']:6.1f} px (64 images)   {ref['xi']:6.1f} px (256 images, reported)")
print(f"({time.time() - t0:.0f} s)")
""")

code(r"""
# All runs, from the stored 256-image evaluations
runs = F.load_runs(SIZE)
def fmt(s, key):
    if s.get(key) is None: return "n/a"
    c = s.get(f"{key}_censored")
    v = {"above": f"≥ {s[key]:.0f}", "below": f"≤ {s[key]:.0f}"}.get(c, f"{s[key]:.0f}")
    return v + (" †" if s.get(f"{key}_unreliable") else "")
lines = ["| family | model | R (px) | method | seed | ξ_1/2 (px) | ξ_0.8 (px) | spots in height range |", "|---|---|---|---|---|---|---|---|"]
order = {"TR": 0, "TF": 1, "PEN": 2, "PENR": 3, "MTF": 4, "RSA": 5}
for r in sorted(runs, key=lambda r: (order.get(r["cfg"].family, 9), r["cfg"].model != "hardrf",
                                    r["cfg"].receptive_field or 0, r["cfg"].objective, r["cfg"].seed)):
    c, s = r["cfg"], r["s"]
    if s is None: continue
    lines.append(f"| {c.family} | {'CNN' if c.model == 'hardrf' else 'U-Net'} | {c.receptive_field or 'global'} | "
                 f"{c.objective} | {c.seed} | {fmt(s, 'xi')} | {fmt(s, 'xi08')} | {100 * s['clean_fraction']:.0f} % |")
display(Markdown("\n".join(lines) + "\n\n† = flagged unreliable by the position-noise guard. ≥ 128: the coherence stays above "
                 "the threshold up to the largest window (the image), which says the order is at least that long, "
                 "not that the sample is a perfect single crystal (the MTF mosaic also gives ξ_1/2 ≥ 128). "
                 "'Spots in height range': fraction of detected peaks with height in [0.75, 1.25]; it checks the spots, "
                 "not the geometry."))
""")

code(r"""
wien = F.wiener_summary(SIZE)
F.fig_xi(runs, wien, SIZE)
display(Image(str(F.OUT / f"xi_vs_R_{SIZE}.png")))
""")

md(r"""
**How to read this figure.** Columns split the orientation (fixed on the left, random on the right) and rows split the pattern, so each row compares the two at the same $R$. The top two rows are at threshold 1/2 (TF and TR, then PEN and PENR), and the bottom row repeats TF and TR at threshold 0.8. Both axes are in pixels, and only the horizontal one is logarithmic. The U-Net has no hard receptive field, so it gets its own slot to the right of the $R$ axis.

- **Dashed line:** $\xi = R$.
- **Dotted line:** the image size (128 px). The grey band is below the family's measurement floor (24 or 32 px).
- **Markers and uncertainty:** circles are flow matching and squares are DDPM. Hollow circles are the two extra TR training seeds. Bars are 95% bootstrap intervals over images; arrows mark censored bounds. A dagger above a group of points, or after a Wiener value, flags it as unreliable.
- **Thin coloured curves:** power-law fits using uncensored seed-0 values only, with the exponent written in the panel. No exponent is fitted for PENR.
- **Green dash-dot line: the Wiener sampler**, i.e. the linear denoiser built from the family's average power spectrum, sampled with the same sampler. It is a periodic Fourier-domain baseline: it assumes periodic boundaries, while the CNN uses zero padding on non-periodic crops, so it is not exactly the optimal linear estimator for these finite crops.

What the panels show:

**TR:** $\xi_{1/2}$ is 35–36, 66–69 and 116–121 px at $R = 18, 34, 66$, roughly linear over this range (exponent 0.9 to 1.1 from 3 uncensored points). By the TR calibration, these samples look like mosaics of domains of size about $R$. Seeds 1 and 2 follow the same trend (65 and 68 px at $R = 34$). At $R = 66$ they are censored at the image size, and at the 0.8 threshold they give 56 and 55 px against 52 px for seed 0.

**TF:** with $R = 18$, $\xi_{1/2}$ is censored at the image size, but $\xi_{0.8}$ is 65 px (flagged †) for FM and 86 px for DDPM. From $R = 34$ up, both thresholds are censored at the image size.

**PEN:** $\xi_{1/2} = 87$–101 px at $R = 18$, and censored at the image size from $R = 34$, even though the Wiener sampler's PEN samples stay below the usable threshold. So PEN suggests that coherence can extend beyond $R$ even when the Wiener sampler doesn't reproduce it, contrary to my first guess after TF vs TR. The Wiener value is flagged unreliable by the position-noise guard, so this is suggestive rather than proven.

**PENR**, the same tiling with random orientations: 34, 45 and 80 px. The $R = 18$ point sits just above the 32 px floor, where the calibration stops being proportional, so I don't fit an exponent. Dropping that point would change it from 0.65 to 0.86, and two points aren't enough to estimate one.

**What this does and doesn't show.**

**The confound.** At the level of the dataset, a fixed orientation and sharp Bragg peaks in the average spectrum are the same thing, and a random orientation turns them into rings. So these results can't tell orientation apart from the shape of the spectrum.

**A competing explanation.** A random orientation might simply be harder to learn for a CNN that isn't rotation-equivariant. The $R = 130$ CNN and the U-Net can generate coherent TR samples. Whether small CNNs fail to *coordinate* orientations, or just handle them less well, is a hypothesis, not something I separated experimentally.

**What is solid.** Under these training and sampling settings, for $R$ = 18 to 66, orientation domains persist in TR and PENR, unlike TF and PEN. A local denoiser isn't cut off from the rest of the image during sampling: successive evaluations overlap, so a one-step receptive field doesn't impose an $R$-sized bound on the coherence of the final sample (TF and PEN go well beyond $R$). The gallery shows the domains:
""")

code(r"""
F.fig_gallery(runs, SIZE)
display(Image(str(F.OUT / f"gallery_{SIZE}.png")))
""")

md(r"""
**Watching a sample form.** Diffusion papers often show a sample going from noise to image. Here that picture is also evidence.

**Panel (a):** the noisy image $x_t$ along the sampling path of the $R = 18$ CNN, from $t = 0.2$ to the final sample at $t = 1$.

**Panel (b):** the network's current *guess* of the final image, $\hat x_0 = x_t + (1 - t)\,\hat v$, at **earlier** times, since that is where things get decided. Each guess is coloured by its estimated local orientation, modulo the pattern's symmetry, smoothed over about 1.6 lattice spacings, so a sharp colour change marks a domain wall. The colour bar has two scales because the colours wrap around every 60° for the lattice (6-fold symmetry) and every 36° for Penrose (10-fold). The processing has costs, so treat the early maps as indicative. Early guesses are faint, so they are contrast-stretched before the spots are detected. The orientation is normalized, so the colours don't show how confident the estimate is. Two separate regions can share a colour.

Every row starts from the same noise (seed 1). The U-Net row uses a finer time grid, shown in orange. (About a minute on CPU.)
""")

code(r"""
import figure_trajectory as T
display(Image(str(T.figure_maps(seed=1, out=F.OUT / "trajectory_128.png"))))
""")

md(r"""
One sample is an anecdote, so the curve below compares each guess with the sample's own final orientation map, on 16 samples per model.

**The score** is the mean of $\cos m(\theta_t - \theta_\text{final})$ over the final points, where $\theta$ is the local orientation and $m = 6$ (lattice) or $10$ (Penrose). $\theta_t$ is read at the nearest point of the guess, and a final point counts 0 if no guess point lies within $a$.

This score is not a fraction of the map that has frozen. A score of 0.5 can also come from moderate angle errors everywhere. It is also a temporal agreement, not a spatial one: a stable picture with several domains scores 1.

The curve is precomputed, because the sampling takes about 7 minutes on CPU (`scripts/figure_trajectory.py`).
""")

code(r"""
display(Image(str(T.figure_freezing(out=F.OUT / "freezing_128.png"))))
""")

md(r"""
**TR, CNN $R = 18$:** the mean agreement is already 0.55 at $t = 0.04$, then rises slowly: 0.80 at $t = 0.34$ and 0.94 at $t = 0.64$. In the maps, the domains grow and merge, but some walls remain at the end.

**TR, U-Net (one seed only):** its row in panel (b) is a zoom on $t = 0.04$ to $0.056$ (orange times), integrated with 250 steps instead of 50. The final sample is the same. In this example the guess goes from two orientations sharing the image to a single dominant one in about 0.016 of time.

This does not establish that information had to cross the image at that moment. The switch may have been prepared earlier, and this is a guess $\hat x_0$, not the state $x_t$.

The U-Net's global view makes direct coordination possible. Averaged over 16 samples with the 50-step sampler, the agreement is 0.98 at $t = 0.10$ and reaches 1.00 (to two decimals) at $t = 0.12$.

**PEN vs PENR, CNN $R = 18$:** this is the cleanest comparison, with the same network and the same tiling. Both start out scattered (0.22 and 0.13 at $t = 0.04$). PEN reaches 0.86 at $t = 0.34$ and 0.99 at $t = 0.64$, and its final samples have a single orientation. PENR is only at 0.45 and 0.86 at the same times, and its final samples keep domains. A possible mechanism, consistent with this but not proven: on PEN a rotated patch is unlikely under the data, so the denoiser pulls it back, whereas on PENR every orientation is locally plausible.
""")

md(r"""
The MTF positive control works too. Both the CNN ($R = 130$) and the U-Net give $\xi_{0.8} = 53$ px (52.8 and 53.1), matching the training mosaics (53 px, 95 % interval [52, 55]) within uncertainty. MTF is built from domains of a known mean size (32 px), and its reference $\xi$ is measured on the data themselves. The measurement can see a finite $\xi$, and both models reproduce the reference's measured $\xi_{0.8}$ within uncertainty. That is one ensemble statistic: it doesn't check the full domain-size distribution.

## 5. Try it: draw new samples

Pick a model and a seed. The CNNs with $R = 18$, $34$, $66$ and the U-Net were all trained on TR. Points are coloured by local orientation, so you can see the domains shrink as $R$ shrinks. On a CPU runtime one image takes about 5 to 30 s (the U-Net is the slowest).
""")

code(r"""
MODELS = {"CNN, R = 18": "TR_hrf18_fm-v_128_s0", "CNN, R = 34": "TR_hrf34_fm-v_128_s0",
          "CNN, R = 66": "TR_hrf66_fm-v_128_s0", "U-Net (global)": "TR_unet_fm-v_128_s0"}
_cache = {}
def load_model(run):
    if run not in _cache:
        cfg = RunCfg.load(f"runs/{run}/config.json")
        net = build(cfg).eval()
        net.load_state_dict(torch.load(f"runs/{run}/ema_30000.pt", map_location="cpu", weights_only=False)["ema"])
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _cache[run] = (net.to(dev), O.make(cfg.objective, cfg.pred), dev)
    return _cache[run]

def draw(model="CNN, R = 34", seed=0, ax=None):
    net, obj, dev = load_model(MODELS[model])
    with torch.no_grad():
        x = SA.sample(net, obj, 1, SIZE, "heun", 50, seed=seed, device=dev)
    img = np.clip((x[0, 0].numpy() + 1) / 2, 0, 1)
    pts = detect(img).points
    show = ax is None
    if show: fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.imshow(img, cmap="gray_r", vmin=0, vmax=4, extent=(0, SIZE, SIZE, 0))
    ax.scatter(pts[:, 0], pts[:, 1], c=F.local_colour(pts, "TR", A), cmap="twilight", vmin=0, vmax=1, s=7, linewidths=0)
    ax.set_title(f"{model}, seed {seed}", fontsize=9); ax.axis("off")
    if show: plt.show()

# one sample per model (static, so it also shows in the HTML export)
fig, axes = plt.subplots(1, 4, figsize=(15, 4))
for ax, m in zip(axes, MODELS):
    draw(m, seed=1, ax=ax)
plt.tight_layout(); plt.show()
""")

code(r"""
# Interactive version (works in Colab and Jupyter)
try:
    import ipywidgets as W
    W.interact_manual(draw, model=W.Dropdown(options=list(MODELS)), seed=W.IntSlider(0, 0, 50), ax=W.fixed(None))
except ImportError:
    print("ipywidgets not available: call draw('CNN, R = 18', seed=3) directly")
""")

md(r"""
## 6. Result 2: the U-Net's width follows the data, its output doesn't

The U-Net has no receptive-field limit, so I measure how far it actually looks. The **effective receptive field** $R_\text{eff,50}$ (or $R_\text{eff,90}$) is the **side length** of the smallest centred square holding 50 % (90 %) of the L1 mass of $|\partial \hat x_0(c) / \partial x_t|$. The Jacobian is computed by backprop (lecture 2). At each of 9 noise levels, I average its absolute values over 8 held-out images and four central output pixels, recentering each map on its output pixel. So 121 px means a square of half-width 60 px, i.e. nearly the whole image. I compute the same width $R_W$ for the Wiener filter $H(k) = \alpha P(k)/(\alpha^2 P(k) + \sigma^2)$ for $x_t = \alpha x + \sigma z$ (flow matching: $\alpha = t$, $\sigma = 1 - t$), which is ridge regression in Fourier space (ML lectures on linear estimators and PCA: for translation-invariant data, the principal components are the Fourier modes).

If the U-Net's locality comes from the data, its width should follow $R_W$ from one family to the next.
""")

code(r"""
F.fig_unet_vs_wiener(runs, wien, SIZE)
display(Image(str(F.OUT / f"unet_vs_wiener_{SIZE}.png")))
""")

code(r"""
lines = ["| family | U-Net R_eff,50, t = 0.1 / 0.5 / 0.9 | U-Net R_eff,90, same t | Wiener R_W,50, same t | gap to Wiener, t = 0.1 / 0.3 | MSE / MSE_Wiener, t = 0.1 / 0.5 |",
         "|---|---|---|---|---|---|"]
for fam in ("RSA", "MTF", "TR", "TF", "PEN", "PENR"):
    u = [r for r in runs if r["cfg"].family == fam and r["cfg"].model == "unet" and r["cfg"].objective == "fm" and r["j"]]
    if not u or fam not in wien: continue
    j, w = u[0]["j"], wien[fam]
    pick = lambda v, idx: " / ".join(f"{v[i]:.0f}" for i in idx)
    m = j["mse_ratio_to_wiener"]
    lines.append(f"| {fam} | {pick(j['R_eff_50'], (0, 4, 8))} | {pick(j['R_eff_90'], (0, 4, 8))} | {pick(w['R_W_50'], (0, 4, 8))} | "
                 f"{j['wiener_gap'][0]:.3f} / {j['wiener_gap'][2]:.3f} | {m[0]:.3f} / {m[4]:.3f} |")
display(Markdown("\n".join(lines) + "\n\nWidths in px (side of the centred square). U-Net trained with flow matching, seed 0; "
                 "8 held-out images."))
""")

md(r"""
$t$ is the flow-matching time: $t = 0.1$ is almost pure noise, $t = 0.9$ is almost clean. The "gap" is $\mathbb E[(\hat x_\text{net} - \hat x_W)^2] / \mathbb E[(\hat x_W - x)^2]$, i.e. how far the network is from Wiener, relative to Wiener's own error.

**Same architecture, different reach.** At $t = 0.1$, the U-Net's 50 % width and the Wiener filter's agree within 30 % in all six families. The widths range from about 10 px on RSA to 70–90 px on the triangular-lattice families (TR/TF: 87/91 px for the U-Net, 69/71 px for Wiener). At later times the U-Net is substantially wider for some families: at $t = 0.4$, it is 2.1 times wider on MTF and 1.9 times on TR. On RSA, the U-Net's output is close to Wiener's at high noise (relative gap 0.001 at $t = 0.1$, 0.045 at $t = 0.3$). For $t = 0.1$–0.5, its 50 % core is narrow (9–11 px), but its 90 % width is still 89–111 px, so the sensitivity has a broad tail. At $t = 0.9$, the 50 %/90 % widths are 55/117 px for the U-Net and 3/63 px for Wiener. This matches Lukoianov et al.'s point about similar *widths*. It doesn't say the outputs agree in general.

**Width isn't the whole story.** On PEN and PENR, the Wiener filter is nearly as wide as the U-Net, but its samples stay below the usable coherence threshold, while the U-Net's samples don't cross the 1/2 threshold up to the image size (0.8 isn't used for Penrose). Its gap to Wiener is close to 1, and its MSE is 0.004 (PEN) and 0.008 (PENR) of Wiener's at $t = 0.5$. The effective width varies by dataset and roughly matches the Wiener width at $t = 0.1$, but the denoising outputs differ a lot on ordered data.

**Memorization.** I compare the median distance from 64 samples to their nearest training image with the same median for 64 held-out images, in raw pixels. The ratios are 0.97 to 1.80 for the U-Nets. This finds no sign of widespread exact copying. It can't exclude occasional copies, shifted copies or memorized patches, and it is hard to read on TF, whose training set densely covers a family with only two parameters (a translation).
""")

code(r"""
for f in sorted(glob.glob("results/memorization_*.json")):
    d = json.load(open(f))
    for run, v in d.items():
        if "unet" in run:
            print(f"{run:28s} median NN distance, samples / held-out = {v['ratio_median']:.2f}   "
                  f"(minima: samples {v['samples_min']:.3f}, held-out {v['heldout_min']:.3f})")
""")

md(r"""
## 7. Optional: train a tiny model yourself

This trains a hard-receptive-field CNN on 64×64 TR images (generated on the fly), for a few minutes on a GPU runtime, then draws samples. It's off by default. With only 2,000 steps it won't be as clean as the real runs, but you can see domains of size about $R$ appear.
""")

code(r"""
RUN_MINI_TRAINING = False
STEPS, N_S = 2000, 4                      # R = 4 * N_S + 2 = 18 px

if RUN_MINI_TRAINING:
    from lro import data as DATA
    from lro.training import train
    for split, n in (("train", 4000), ("val", 256)):
        if not DATA.path("TR", 64, split).exists():
            DATA.generate("TR", 64, split, n=n, seed=0 if split == "train" else 1)
    cfg = RunCfg(family="TR", size=64, objective="fm", pred="v", model="hardrf", n_s=N_S, steps=STEPS)
    run_dir = train(cfg, run_dir=ROOT / "runs" / "mini" / cfg.name)
    net = build(cfg).eval(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    net.load_state_dict(torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)["ema"])
    with torch.no_grad():
        x = SA.sample(net.to(dev), O.make("fm", "v"), 4, 64, "heun", 50, seed=0, device=dev)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    for ax, im in zip(axes, x[:, 0].numpy()):
        img = np.clip((im + 1) / 2, 0, 1); pts = detect(img).points
        ax.imshow(img, cmap="gray_r", vmin=0, vmax=4)
        ax.scatter(pts[:, 0], pts[:, 1], c=F.local_colour(pts, "TR", geometry(64).a_px), cmap="twilight", s=8, linewidths=0)
        ax.axis("off")
    plt.suptitle(f"{cfg.name}, {STEPS} steps"); plt.show()
""")

md(r"""
## 8. What I take away, and the limits

**Takeaways.** The observations fit parts of both accounts. Under these training and sampling settings, a hard receptive field limits coherence when the dataset's orientation is random (TR, PENR), and not when it is fixed (TF, PEN). PEN suggests that coherence can extend beyond $R$ even when the Wiener sampler doesn't reproduce it, though the Wiener value is flagged unreliable. A fixed orientation can't be told apart from sharp peaks in the average spectrum.

The U-Net's effective width varies with the dataset and roughly matches the Wiener filter's at $t = 0.1$. Its outputs differ substantially from the linear filter's on ordered data.

**Challenges, and what I did about them.** Each ordered reference family (TF, TR, PEN, PENR) needed its own calibration. MTF uses TF's calibration, and RSA gets no $\xi$. Quasicrystal Bragg peaks are at larger $k$, so 0.6 px of position noise already looks like disorder. I added a guard that estimates position noise from pair distances and flags unreliable values (†). The 1/2 threshold saturates the image too early for the lattices, so I added a 0.8 threshold.

Running 45 models with a cap of 6 GPUs per user and preemptible nodes meant every run had to resume exactly from a checkpoint. Resumed runs initially crashed because the random-generator states were loaded onto the GPU. I fixed this by loading checkpoints on the CPU, then copying the model, EMA and optimizer to the GPU. Requeueing from the last task of a job array also restarted the whole array. I fixed this by requeueing `<array id>_<index>`.

**Limitations.** The images are only 21 lattice spacings wide, so many values are censored. A value of "$\ge 128$ px" means "at least the image", not "a perfect crystal". These are 2D toy patterns, not natural images. The CNN's parameter count grows with $R$ (1.49M to 2.47M), which confounds receptive field with capacity in the sweep. Comparisons between families at equal $R$ use identical networks. The U-Net also differs from the CNN in capacity, multiscale processing, attention and GroupNorm.

Only TR has three seeds (FM, $R$ = 18, 34, 66). Everything else has one seed, and every model trained for 30k steps. PENR at $R = 18$ is close to the 32 px measurement floor, so no exponent can be estimated for PENR.

The Wiener baseline is a periodic Fourier-domain filter estimated from 2000 images. Its samples are Gaussian fields, not spot images, so their $\xi$ is the linear hypothesis seen through my detector. Trajectory maps are contrast-stretched, smoothed and normalized. The agreement score is a mean cosine, not a frozen fraction, and the U-Net zoom is a single seed. The U-Net's $R_\text{eff,50}$ jumps at low noise on RSA. I suspect a diffuse tail of tiny Jacobian values, but I haven't checked.

**References.**

- Kamb, M. & Ganguli, S. (2025). An analytic theory of creativity in convolutional diffusion models. ICML. https://proceedings.mlr.press/v267/kamb25a.html
- Lukoianov, A. et al. (2025). NeurIPS. https://papers.nips.cc/paper_files/paper/2025/hash/88ad9774ffcb7a272457e9396f793a07-Abstract-Conference.html
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}, "colab": {"provenance": []}}
OUT.parent.mkdir(exist_ok=True)
nbf.write(nb, OUT)
print("written", OUT)

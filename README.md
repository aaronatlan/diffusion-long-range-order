# Can a local denoiser draw a perfect crystal?

Diffusion models that generalize seem to rely on *local* denoisers, which mostly look at a patch around each pixel. Two recent papers explain this differently:

- **Architecture.** A finite receptive field plus translation equivariance leads to patch-mosaic samples ([Kamb & Ganguli, ICML 2025](https://arxiv.org/abs/2412.20292)).
- **Data.** Trained networks have locality patterns similar to the optimal linear (Wiener) denoiser, whose width is set by pixel correlations ([Lukoianov et al., NeurIPS 2025](https://arxiv.org/abs/2509.09672)).

On natural images the two pictures are hard to separate. This project uses images with **exact long-range order** (crystals and quasicrystals), where they make different predictions. It trains diffusion models whose denoiser has an exactly controlled receptive field $R$, and measures how far order reaches in what they generate, as a coherence length $\xi$.

Project for MIT 6.7960 Deep Learning (Fall 2026). The write-up is in [`report/writeup.md`](report/writeup.md). The notebook [`notebooks/deliverable.ipynb`](notebooks/deliverable.ipynb) holds every number, the run list and a longer discussion. It runs on Colab, where it downloads a 126 MB results package by itself: [open in Colab](https://colab.research.google.com/drive/1ZvGjE2E-g9PLq0QQoWvTcxW3_AVVl66x).

![the hard-receptive-field CNN](results/figures/architecture_cnn.png)

## Setup

**Data.** 128×128 images of Gaussian spots, 20k training images per family:

| family | pattern | role |
|---|---|---|
| TF | triangular lattice, fixed orientation | long-range order, sharp Bragg peaks in the average spectrum |
| TR | triangular lattice, random orientation per image | same local look, but the average spectrum is a ring |
| PEN | Penrose tiling vertices, fixed orientation | quasicrystal: ordered, no period |
| PENR | Penrose tiling, random orientation | tests the role of orientation directly |
| RSA | random sequential adsorption | dense but disordered |
| MTF | mosaic of TF domains (mean size 32 px) | positive control with a finite, known order |

**Models.** The main instrument is a CNN with an exact receptive field $R = 4n_s + 2$ px. It applies a 2×2 pixel-unshuffle, then 32 residual blocks: $n_s$ of them use a 3×3 convolution and the rest a 1×1. Normalization is a per-pixel LayerNorm, and a test checks locality bit for bit. The global reference is a 6.6M-parameter U-Net with GroupNorm and self-attention. Both are trained with flow matching, and also with DDPM on TR, TF and PEN, for 30k steps each, 45 runs in total.

**Measurements.**

- **Coherence length $\xi$.** It is the window size at which a normalized Bragg coherence falls below 1/2, or 0.8 for the lattices. Each ordered family is calibrated on mosaics of known domain size.
- **Effective receptive field $R_\text{eff}$.** It is read from the Jacobian of the denoiser.
- **Wiener comparison.** Both quantities are compared with the Wiener filter built from each family's power spectrum, which is also used as a sampler.

## Results

![coherence length against receptive field](results/figures/xi_vs_R_128.png)

- **Random orientation, hard receptive field: order stays short.**
  - TR gives $\xi_{1/2}$ = 33–36, 65–69 and 116 to ≥ 128 px at $R$ = 18, 34, 66 over three seeds (two seeds reach the image size at $R = 66$), roughly $2R$.
  - PENR, the same tiling as PEN with a random orientation, gives 34, 45 and 80 px.
- **Fixed orientation (TF, PEN): order goes much further.** PEN gives 87–101 px at $R = 18$ and stays coherent across the whole image for $R \ge 34$, even though the Wiener sampler's PEN samples stay below threshold (a value the noise guard flags as unreliable).
  - A fixed orientation is the same thing as sharp Bragg peaks in the average spectrum, so the two can't be separated here.
  - So PEN suggests that coherence can extend beyond $R$ even when the Wiener sampler doesn't reproduce it, though the flagged Wiener value makes this suggestive rather than proven.
- **The trajectories suggest a mechanism.** Following the network's guess of the final image during sampling, PEN's misaligned patches get pulled into the single orientation of the data, while PENR keeps its domain walls.
- **The U-Net's width varies with the data, but its output differs substantially from Wiener's.**
  - At $t = 0.1$ its 50 % Jacobian width matches the Wiener filter's within 30 % on all six families: about 10 px on RSA and 70–90 px on the lattices.
  - On Penrose, the Wiener filter has a 123 to 255 times larger error at $t = 0.5$.
- **Controls.** The MTF control reproduces the data's $\xi_{0.8}$ (53 px). A nearest-neighbour check finds no sign of widespread copying of training images.

![denoising trajectories](results/figures/trajectory_128.png)

**Limitations.**

- The images are only 21 lattice spacings wide, so many values are censored at the image size.
- The CNN's parameter count grows with $R$, which affects the $\xi(R)$ slope but not the comparisons between families at equal $R$.
- Most configurations have a single seed.
- The Wiener baseline assumes periodic boundaries.
- The data are 2D toy patterns.

## Reproduce

```bash
uv venv && uv pip install -e ".[dev,train,notebook]"
pytest -q
```

| step | command |
|---|---|
| datasets (all families, 20k + 2k images) | `python scripts/make_data.py --size 128 --families TF,TR,PEN,PENR,RSA,MTF,FIB` |
| calibration of the coherence length | `python scripts/calibrate_metric.py --size 128` |
| training, one line of a wave file | `python scripts/train.py --wave configs/W1.tsv --row 3` (Slurm: `bash scripts/slurm/submit_wave.sh configs/W1.tsv`) |
| samples and their evaluation | `python scripts/sample.py --wave configs/W1.tsv --row 3` |
| effective receptive field and gap to Wiener | `python scripts/jacobian.py --wave configs/W1.tsv --row 3` |
| Wiener filters and sampler | `python scripts/wiener.py --size 128` |
| memorization check | `python scripts/memorization.py configs/W1.tsv` |
| tables and figures | `python scripts/summarize_wave.py configs/W1.tsv`, `python scripts/make_figures.py`, `python scripts/figure_trajectory.py`, `python scripts/figure_architecture.py` |

- **Wave files.** Each wave file in `configs/` lists one run per line (family, model, receptive field, method, seed).
- **Where things go.** Large files (datasets, checkpoints, samples) go to `data/` and `runs/`, which are not tracked. Small result files are versioned in `results/`.
- **Lab log.** Every reported number traces back to an entry of [`results/RESULTS_LOG.md`](results/RESULTS_LOG.md), with the exact command. The log is written in French.
- **Hardware.** Training ran on MIT ORCD Engaging (L40S GPUs), with exact resume after preemption.

## Layout

```
src/lro/          patterns, rendering, spot detection, coherence length, models (hard-RF CNN, U-Net),
                  objectives (flow matching, DDPM), samplers, training, Wiener filter
scripts/          data, calibration, training, sampling, analysis, figures, Slurm jobs
configs/          one .tsv file per wave of runs
results/          calibration, per-wave summaries, Wiener summaries, figures, lab log
report/           write-up
notebooks/        course notebook (outputs included)
tests/            pytest suite (locality of the CNN, metric calibration, samplers, exact resume, ...)
```

## License

MIT, see [LICENSE](LICENSE).

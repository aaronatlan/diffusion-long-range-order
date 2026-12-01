# Can a local denoiser draw a perfect crystal?

*MIT 6.7960 Deep Learning, Fall 2026. Aaron Atlan. The [Colab notebook](https://colab.research.google.com/drive/1ZvGjE2E-g9PLq0QQoWvTcxW3_AVVl66x) has every number, the run list, definitions and a longer discussion.*

## (a) Problem

Diffusion models that generalize seem to rely on *local* denoisers. Two motivating hypotheses explain this differently:

- **Architecture** (Kamb & Ganguli, ICML 2025): a finite receptive field plus translation equivariance.
- **Data** (Lukoianov et al., NeurIPS 2025): trained networks have locality similar to the optimal linear (Wiener) denoiser, whose width comes from pixel correlations.

On natural images the two are hard to separate, and the answer matters because it says whether a diffusion model can build structure larger than what its denoiser sees at once. Crystals and quasicrystals (ordered but not periodic) have exact long-range order, so I can ask how far order reaches in generated samples, as a coherence length $\xi$, against the denoiser's receptive field $R$.

## (b) Approach

I trained on 128×128 images of Gaussian spots (triangular-lattice spacing $a = 6$ px, similar densities), 20k per family:

- a triangular lattice with fixed (TF) or random (TR) orientation.
- a Penrose tiling with fixed (PEN) or random (PENR) orientation.
- disordered random sequential adsorption (RSA).
- MTF, a mosaic of TF domains used as a finite-order control.

**Models.** The main model is a CNN with an exact receptive field $R = 4n_s+2$. It starts with a 2×2 pixel-unshuffle followed by 32 residual blocks, where the first $n_s$ use 3×3 convolutions (lecture 4), and the others use 1×1. It uses a per-pixel LayerNorm because GroupNorm would mix all positions (lecture 8). A test checks that pixels outside the window leave the output unchanged bit for bit. The depth is fixed, but the parameter count grows with $R$ (1.55M at $R=18$, 1.95M at $R=66$). As a global reference I use a 6.6M-parameter U-Net.

I expected the CNN with an exact receptive field $R$ to isolate the architectural constraint, because each output pixel sees only an $R \times R$ window of its input, so any order beyond $R$ has to build up over the sampling steps. The orientation pairs (TF/TR, PEN/PENR) and the Wiener baseline probe which data properties let coherence extend beyond $R$. Both architectures are trained for 30k steps with flow matching ($t=0$ noise, $t=1$ data), and also with DDPM on TR, TF and PEN (lecture 16).

![the hard-receptive-field CNN](../results/figures/architecture_cnn.png)

**Measurements.**
- **$\boldsymbol{\xi}$:** the window size where a normalized Bragg coherence falls below 1/2 (also 0.8 for the lattices). The coherence measures how well one plane wave fits the detected spots in a window, normalized between a perfect pattern and RSA. The ordered reference families are calibrated on mosaics of known domain size $D$. For TR, $\xi_{1/2} \approx 1.87D$.
- **$\boldsymbol{R_{\mathrm{eff},50/90}}$:** the side of the centred square holding 50 % or 90 % of the denoiser's absolute Jacobian mass.
- **Wiener comparison:** I compare both quantities to the Wiener filter built from each family's spectrum (for $x_t = t\,x + (1-t)\,z$), which I also sample from.

## (c) Results and challenges

**A hard receptive field keeps order short when the orientation is random.**

![Coherence length against CNN receptive field, in pixels, for TR, TF, PEN and PENR](../results/figures/xi_vs_R_writeup_128.png)

*Threshold 1/2 (0.8 for TR and TF is in the notebook). Arrows mark bounds, bars are 95 % bootstrap intervals, markers are slightly offset. † Flagged by the position-noise guard.*

- **TR:** $\xi_{1/2}$ is 33–36, 65–69 and 116 to $\ge 128$ px at $R = 18, 34, 66$ over three seeds (two seeds reach the image size at $R = 66$), roughly linear in $R$. These samples look like mosaics of domains of size $\approx R$.
- **TF (fixed orientation):** $\xi_{1/2}\ge128$ px already at $R=18$, unlike TR. From $R=34$, coherence stays above both thresholds across the whole image.
- **PEN (fixed orientation):** $\xi_{1/2} = 87$–101 px at $R = 18$, and above threshold across the whole image for $R \ge 34$, even though Wiener samples stay below threshold (a value the noise guard flags as unreliable).
- **PENR (same tiling, random orientation):** $\xi_{1/2}$ drops to 34, 45 and 80 px. The first point is near the 32 px floor, so I fit no exponent.

A fixed orientation is the same thing as sharp Bragg peaks in the dataset spectrum, so I can't separate the two. A random orientation may also just be harder for a CNN that isn't rotation-equivariant. So PEN suggests that coherence can extend beyond $R$ even when the Wiener sampler doesn't reproduce it, though the flagged Wiener value makes this suggestive rather than proven. In the MTF control, the CNN with $R = 130$ and the U-Net both reproduce the reference's measured $\xi_{0.8}$ (53 px) within uncertainty.

**The trajectories suggest a mechanism.**

![denoising trajectories](../results/figures/trajectory_128.png)

*All rows start from the same noise (seed 1). Orange times mark the U-Net zoom, integrated with 250 steps instead of 50.*

I compare each intermediate guess of the final image with the final orientation map (mean $\cos m\Delta\theta$, with $m = 6$ for the lattice and 10 for Penrose, over 16 samples). For the $R = 18$ CNN, at $t = 0.34$ the agreement is 0.80 for TR, 0.86 for PEN and 0.45 for PENR. PEN and PENR both start out with mixed local orientations. PEN's patches get pulled into the data's single orientation, while PENR's walls stay. In the example shown, the U-Net's guess goes from two orientations to one between $t = 0.04$ and $0.056$, which its global view makes possible.

**The U-Net's width varies with the data, but its output differs substantially from Wiener's.**

![U-Net vs Wiener](../results/figures/unet_vs_wiener_128.png)

- **Ordered families:** the U-Net's samples stay coherent across the whole image, with $\xi \ge 128$ px at both thresholds for TF and TR, and at 1/2 for PEN and PENR.
- **RSA:** for $t = 0.1$–0.5 it has a narrow core, $R_\text{eff,50} = 9$–11 px against 7–9 px for Wiener, though $R_\text{eff,90}$ is 89–111 px. Its output is close to Wiener's at high noise (squared gap to Wiener's output relative to Wiener's MSE, 0.045 at $t = 0.3$).
- **All six families:** at $t = 0.1$ the two 50 % widths agree within 30 %. At lower noise the U-Net gets wider than Wiener on RSA, MTF, TR and TF (2.1 times on MTF and 1.9 times on TR at $t = 0.4$), but stays within 35 % of Wiener on PEN and PENR.
- **PEN and PENR:** Wiener is nearly as wide, but its MSE is about 255 (PEN) and 123 (PENR) times the U-Net's at $t = 0.5$.
- **Memorization:** a 64-sample nearest-neighbour check finds no sign of widespread copying (median distance to the nearest training image, generated over held-out, 0.97–1.80).

**Challenges.** Making $\xi$ trustworthy took most of the work. I calibrated it for each ordered reference family, added a position-noise guard for quasicrystals and used the 0.8 threshold for the lattices. The guard was needed because 0.6 px of position noise can already look like disorder.

The campaign of 45 runs surfaced two bugs on preemptible nodes. Resumed runs crashed because the RNG states were loaded on the GPU, so I changed checkpoint loading to start on the CPU. A requeue restarted the whole job array, which I fixed by requeueing only the affected task.

**Limitations.** The images are only 21 lattice spacings wide, so many $\xi$ values are censored. The CNN's parameter count grows with $R$, which affects the $\xi(R)$ slope but not comparisons between families at equal $R$. Most configurations have a single training seed. The Wiener baseline assumes periodic boundaries. These results concern 2D toy patterns.

**Conclusion.** A local denoiser can generate coherence well beyond its receptive field, so locality alone does not set the coherence length. In our experiments, this occurs with fixed orientations, while random-orientation patterns retain domains at small $R$. The results therefore suggest that both architecture and data structure matter. Reaching image-wide measured coherence in these finite images does not establish perfect crystals at arbitrary scales.

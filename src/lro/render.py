"""From point patterns to images, and the matched Gaussian random field (GRF) control.

Rendering
---------
Each point becomes an isotropic Gaussian blob of standard deviation sigma (px), peak value 1:
    I(x, y) = clip( sum_j exp(-((x - x_j)^2 + (y - y_j)^2) / (2 sigma^2)), 0, 1 ).
Pixel (row y, column x) has its centre at (x + 0.5, y + 0.5) in px. Points come in units of a
(``patterns.py``) and are multiplied by a_px. The Gaussian is separable, exp(-(dx^2 + dy^2)/..)
= exp(-dx^2/..) exp(-dy^2/..), so the whole image is one matrix product Gy^T Gx with
Gx[j, x] = exp(-(x + 0.5 - x_j)^2 / (2 sigma^2)): fast, and exact.
The clip only matters for Poisson points (overlapping blobs); with sigma = 1 px and the minimum
distances of the ordered families (>= 3.8 px), neighbouring blobs add at most ~3 % to a peak.

Model range and storage: diffusion models work on [-1, 1] (x = 2 I - 1); datasets are stored as
uint8 (I * 255), which is 4x smaller than float32 and loses at most 1/510 per pixel.

Matched Gaussian random field
-----------------------------
A stationary Gaussian process (6.790 lec 19) is fully specified by its mean and its covariance
k(r, r') = k(r - r'). For a stationary process the covariance is diagonal in Fourier space: its
eigenvalues are the power spectrum P(q). Sampling is therefore: draw white noise, multiply its
Fourier transform by sqrt(P), transform back. The result has exactly the second-order statistics
(mean, covariance, spectrum) of the reference images, and nothing else: no points, no
higher-order statistics. It is what the optimal *linear* denoiser 'sees' of the data.
Caveat: for TF the spectrum is concentrated on Bragg peaks, so the GRF is a random sum of the
lattice's own plane waves and is still periodic; the control is meaningful for TR (isotropic
spectrum), which is where the experiment needs it.
"""

from __future__ import annotations

import numpy as np

from .config import geometry


def render(points_a: np.ndarray, size: int, a_px: float | None = None,
           sigma_px: float | None = None) -> np.ndarray:
    """Image (size x size, float32 in [0, 1], indexed [y, x]) of a point pattern given in units of a."""
    g = geometry(size)
    a_px = g.a_px if a_px is None else a_px
    sigma_px = g.sigma_px if sigma_px is None else sigma_px
    p = points_a * a_px
    centres = np.arange(size) + 0.5
    gx = np.exp(-((centres[None, :] - p[:, 0:1]) ** 2) / (2.0 * sigma_px ** 2))   # (n, size)
    gy = np.exp(-((centres[None, :] - p[:, 1:2]) ** 2) / (2.0 * sigma_px ** 2))   # (n, size)
    img = gy.T @ gx                                                                  # [y, x]
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def to_model(img01: np.ndarray) -> np.ndarray:
    """[0, 1] -> [-1, 1], the input range of the diffusion models."""
    return (2.0 * img01 - 1.0).astype(np.float32)


def from_model(x: np.ndarray) -> np.ndarray:
    """[-1, 1] -> [0, 1] (clipped)."""
    return np.clip((x + 1.0) / 2.0, 0.0, 1.0).astype(np.float32)


def to_uint8(img01: np.ndarray) -> np.ndarray:
    return np.round(np.clip(img01, 0.0, 1.0) * 255.0).astype(np.uint8)


def from_uint8(u8: np.ndarray) -> np.ndarray:
    return u8.astype(np.float32) / 255.0


# ---------------------------------------------------------------------------------------------
# Matched Gaussian random field
# ---------------------------------------------------------------------------------------------


def power_spectrum(images: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Mean |FFT|^2 / N_pix of mean-subtracted images (shape (size, size), unshifted), plus the
    mean and standard deviation of the pixel values (all images pooled)."""
    x = images.astype(np.float64)
    mean = float(x.mean())
    centred = x - mean
    P = np.mean(np.abs(np.fft.fft2(centred)) ** 2, axis=0) / x[0].size
    return P, mean, float(x.std())


def gaussian_field(rng: np.random.Generator, P: np.ndarray, mean: float, n: int) -> np.ndarray:
    """n samples of the stationary Gaussian field with power spectrum P and mean ``mean``.

    White noise w has |FFT(w)|^2 = N_pix on average; filtering by sqrt(P) gives a field whose mean
    |FFT|^2 / N_pix is P, i.e. the same covariance as the reference images (periodic boundary).
    """
    size = P.shape[0]
    w = rng.standard_normal((n, size, size))
    field = np.real(np.fft.ifft2(np.fft.fft2(w) * np.sqrt(P)[None]))
    return (mean + field).astype(np.float32)

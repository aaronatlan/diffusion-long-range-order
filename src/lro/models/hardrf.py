"""CNN with a hard receptive field R: the main instrument of the experiment.

What it must guarantee
----------------------
The output at a pixel depends on the input pixels of a window of side exactly R = 4 n_s + 2,
and on nothing else, bit for bit. That is the whole point: if the samples of this model show
order over a length xi >> R, the order cannot come from the denoiser "seeing" that far at once.

Architecture (input and output: one channel, size x size)
---------------------------------------------------------
    PixelUnshuffle(2)       1 x S x S  ->  4 x S/2 x S/2. Each 2x2 block of pixels becomes one
                            "inner" pixel with 4 channels. Lossless (a reshape), and it halves
                            the spatial size, so every conv costs 4x less (6.7960 lec 4: stride
                            enlarges the receptive field; here without throwing information away).
    stem: 1x1 conv          4 -> C channels
    32 residual blocks      x <- x + F_k(x, s), k = 3 for the first n_s blocks, k = 1 after.
                            F_k = 1x1 conv o SiLU o conv_kxk o SiLU o FiLM(s) o LayerNorm_pixel.
    head                    LayerNorm_pixel, SiLU, 1x1 conv C -> 4, PixelShuffle(2) -> 1 x S x S.

Receptive field. Only the k x k convs see neighbours: each 3x3 conv widens the window by one
inner pixel on each side (6.7960 lec 4: stacked 3x3 kernels see 3, 5, 7, ... pixels). After n_s
of them an inner pixel sees (2 n_s + 1) inner pixels, i.e. 2 (2 n_s + 1) = 4 n_s + 2 input pixels.
Everything else (1x1 convs, SiLU, per-pixel LayerNorm, FiLM, residual additions) acts pixel by
pixel. Padding is zero ("same"): the images are not periodic (patterns are cropped), so wrapping
around would invent neighbours that do not exist.

Why a fixed depth of 32 blocks. If small R also meant a shallower network, a change of xi with R
could come from the lost capacity, not from the lost field of view. The 1x1 blocks keep the depth
(and roughly the number of parameters) constant, so R is the only thing that changes.

Why a per-pixel LayerNorm (6.7960 lec 8, normalization variants). BatchNorm averages over the
batch and all positions, GroupNorm over all positions of a group of channels: both would let
every pixel influence every other one through the statistics, i.e. a global operation that
silently breaks the receptive field. LayerNorm over the channels of one pixel does not.

Time conditioning (FiLM). The network gets the noise level s in [0, 1] (NOTATION). s goes
through sinusoidal features and a small MLP; each block turns the result into a per-channel
scale and shift, h <- h (1 + gamma(s)) + beta(s). It is the same for every pixel, so it does not
break locality (it depends only on s, not on the image).

Residual blocks (6.7960 lec 8, deep residual learning). The last conv of each block and the head
are initialised to zero, so at initialisation every block is the identity and the output is 0:
training a 32-block network starts from a well-behaved function (identity mappings).

Translation. Convolutions are translation-equivariant (6.7960 lec 4) but PixelUnshuffle(2) is
only equivariant to even shifts: the dependency window of an output pixel is aligned on the 2x2
grid, so it extends 2 n_s or 2 n_s + 1 pixels to each side depending on the parity of the pixel.
The data are invariant to all translations, so this costs nothing in expressivity.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import HARDRF_DEPTH, hardrf_receptive_field


class PixelLayerNorm(nn.Module):
    """LayerNorm over the channels of each pixel (never across pixels)."""

    def __init__(self, c: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # x: (B, C, H, W)
        mu = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        x = (x - mu) / torch.sqrt(var + self.eps)
        return x * self.weight[:, None, None] + self.bias[:, None, None]


def time_features(s: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal features of s in [0, 1] (as the positional encodings of lec 6, but for time)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10_000.0) * torch.arange(half, device=s.device) / half)
    ang = 1000.0 * s.float()[:, None] * freqs[None, :]     # s in [0, 1] -> "t" in [0, 1000]
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)


class Block(nn.Module):
    def __init__(self, c: int, k: int, t_dim: int):
        super().__init__()
        self.norm = PixelLayerNorm(c)
        self.film = nn.Linear(t_dim, 2 * c)
        self.conv = nn.Conv2d(c, c, k, padding=k // 2)
        self.out = nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(temb)[:, :, None, None].chunk(2, dim=1)
        h = self.norm(x) * (1 + gamma) + beta
        h = self.out(F.silu(self.conv(F.silu(h))))
        return x + h


class HardRF(nn.Module):
    def __init__(self, n_s: int, width: int = 64, depth: int = HARDRF_DEPTH, t_feat: int = 128):
        super().__init__()
        if not 0 <= n_s <= depth:
            raise ValueError(f"n_s must be in [0, {depth}]")
        self.n_s, self.depth = n_s, depth
        self.receptive_field = hardrf_receptive_field(n_s)
        t_dim = 2 * t_feat
        self.t_feat = t_feat
        self.t_mlp = nn.Sequential(nn.Linear(t_feat, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.down = nn.PixelUnshuffle(2)
        self.stem = nn.Conv2d(4, width, 1)
        self.blocks = nn.ModuleList(Block(width, 3 if i < n_s else 1, t_dim) for i in range(depth))
        self.head_norm = PixelLayerNorm(width)
        self.head = nn.Conv2d(width, 4, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.up = nn.PixelShuffle(2)

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, S, S) noisy image; s: (B,) noise level in [0, 1]. Returns (B, 1, S, S)."""
        temb = self.t_mlp(time_features(s, self.t_feat).to(self.stem.weight.dtype))
        h = self.stem(self.down(x))
        for blk in self.blocks:
            h = blk(h, temb)
        return self.up(self.head(F.silu(self.head_norm(h))))


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

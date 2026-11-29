"""Global reference denoiser: a standard DDPM U-Net (Ho et al. 2020), smaller.

Role in the experiment. The hard-RF CNN sees exactly R pixels; the U-Net sees the whole image
(its receptive field is global by construction: GroupNorm statistics, self-attention and
downsampling to 16 x 16). It is the "unconstrained" reference. Kamb & Ganguli argue that trained
U-Nets nevertheless behave locally; measuring its effective receptive field R_eff (Jacobian of the
denoiser, models/rf.py) and the xi of its samples is part of the question.

Architecture (6.7960 lec 16: "Network (U-net, ViT)" as the noise-conditional network)
------------------------------------------------------------------------------------
Encoder: at each resolution 2 residual blocks, then a stride-2 3x3 conv (128 -> 64 -> 32 -> 16).
Channels base * (1, 2, 4, 4) = 32, 64, 128, 128 for 128 x 128 (geometry(size).unet_channel_mult).
Middle: residual block, self-attention, residual block at 16 x 16.
Decoder: mirror of the encoder; at each resolution the features saved by the encoder are
concatenated (skip connections, the "U"), then nearest-neighbour upsampling + 3x3 conv.
Self-attention (6.7960 lec 6) on the 16 x 16 = 256 positions, 4 heads, after each block at 16 x 16.
Residual block: GroupNorm, SiLU, 3x3 conv, + time scale/shift, GroupNorm, SiLU, 3x3 conv, + skip
(6.7960 lec 8: residual learning; GroupNorm, "widely used in diffusion models ... U-net").
Time: the same sinusoidal features + MLP as the hard-RF CNN.
Output convs of the residual and attention branches, and the final conv, start at zero (as in
the hard-RF CNN: identity blocks and zero output at initialisation).

Size. base = 32 gives ~7 M parameters, about 3x the hard-RF CNN (1.5-2.5 M). The DDPM paper's
CIFAR model (35 M) would be 15x larger: a better xi could then come from capacity rather than
from the global field of view. 3x keeps the reference competent without that confound; the
parameter count is reported with every result.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import geometry
from .hardrf import time_features


def _gn(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(min(32, c // 4), c)


def _zero(m: nn.Module) -> nn.Module:
    for p in m.parameters():
        nn.init.zeros_(p)
    return m


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, t_dim: int):
        super().__init__()
        self.n1, self.c1 = _gn(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(t_dim, 2 * cout)
        self.n2, self.c2 = _gn(cout), _zero(nn.Conv2d(cout, cout, 3, padding=1))
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x)))
        scale, shift = self.t(temb)[:, :, None, None].chunk(2, dim=1)
        h = self.n2(h) * (1 + scale) + shift
        return self.skip(x) + self.c2(F.silu(h))


class Attention(nn.Module):
    def __init__(self, c: int, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.norm = _gn(c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.proj = _zero(nn.Conv2d(c, c, 1))

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(B, 3, self.heads, C // self.heads, H * W).unbind(1)
        out = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2),
                                             v.transpose(-1, -2))       # (B, heads, HW, C/heads)
        return x + self.proj(out.transpose(-1, -2).reshape(B, C, H, W))


class UNet(nn.Module):
    def __init__(self, size: int, base: int = 32, n_res: int = 2, attn_res: int = 16,
                 t_feat: int = 128):
        super().__init__()
        mult = geometry(size).unet_channel_mult
        t_dim = 4 * base
        self.t_feat = t_feat
        self.t_mlp = nn.Sequential(nn.Linear(t_feat, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.stem = nn.Conv2d(1, base, 3, padding=1)
        chans = [base * m for m in mult]
        self.down = nn.ModuleList()
        skips, c, res = [base], base, size
        for i, ch in enumerate(chans):
            for _ in range(n_res):
                blk = nn.ModuleList([ResBlock(c, ch, t_dim)])
                if res == attn_res:
                    blk.append(Attention(ch))
                self.down.append(blk)
                c = ch
                skips.append(c)
            if i < len(chans) - 1:
                self.down.append(nn.ModuleList([nn.Conv2d(c, c, 3, stride=2, padding=1)]))
                skips.append(c)
                res //= 2
        self.mid = nn.ModuleList([ResBlock(c, c, t_dim), Attention(c), ResBlock(c, c, t_dim)])
        self.up = nn.ModuleList()
        for i, ch in reversed(list(enumerate(chans))):
            for _ in range(n_res + 1):
                blk = nn.ModuleList([ResBlock(c + skips.pop(), ch, t_dim)])
                if res == attn_res:
                    blk.append(Attention(ch))
                self.up.append(blk)
                c = ch
            if i > 0:
                self.up.append(nn.ModuleList([nn.Upsample(scale_factor=2, mode="nearest"),
                                              nn.Conv2d(c, c, 3, padding=1)]))
                res *= 2
        self.out_norm = _gn(c)
        self.out = _zero(nn.Conv2d(c, 1, 3, padding=1))

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        temb = self.t_mlp(time_features(s, self.t_feat).to(self.stem.weight.dtype))
        h = self.stem(x)
        hs = [h]
        for blk in self.down:
            if isinstance(blk[0], ResBlock):
                h = blk[0](h, temb)
                for m in blk[1:]:
                    h = m(h)
            else:
                h = blk[0](h)                      # stride-2 downsampling
            hs.append(h)
        h = self.mid[2](self.mid[1](self.mid[0](h, temb)), temb)
        for blk in self.up:
            if isinstance(blk[0], ResBlock):
                h = blk[0](torch.cat([h, hs.pop()], dim=1), temb)
                for m in blk[1:]:
                    h = m(h)
            else:
                h = blk[1](blk[0](h))              # upsample + conv
        return self.out(F.silu(self.out_norm(h)))

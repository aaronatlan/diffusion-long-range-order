"""Model factory: one place that turns a RunCfg into a network."""

from __future__ import annotations


def build(cfg):
    if cfg.model == "hardrf":
        from .hardrf import HardRF
        return HardRF(cfg.n_s, width=cfg.width)
    if cfg.model == "unet":
        from .unet import UNet
        return UNet(cfg.size)
    raise NotImplementedError(f"model {cfg.model!r} not written yet")

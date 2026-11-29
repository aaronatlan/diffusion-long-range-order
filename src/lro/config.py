"""Configuration of the project: one object per run, and everything that depends on image size.

Two pieces:

- ``Geometry`` / ``geometry(size)``: all choices that depend on the image size (64 or 128 px):
  the receptive fields we test, the window sizes used to measure the coherence length, the
  domain sizes used to calibrate it, the U-Net shape and the batch size. The physics (lattice
  spacing ``a`` and blob width ``sigma``) is the same at both sizes, so going from 64 to 128 only
  enlarges the box (10.7a -> 21.3a).
- ``RunCfg``: the full description of one training run. A line of a ``configs/*.tsv`` file is
  parsed into a ``RunCfg``; the run saves it next to its checkpoint, so every model can be traced
  back to the exact settings that produced it.

Nothing else in the code should branch on the image size or on the training method: they go
through these two objects.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

# ---------------------------------------------------------------------------------------------
# Physical constants, shared by both image sizes (see context/DECISIONS.md, 2026-11-25)
# ---------------------------------------------------------------------------------------------

A_PX = 6.0          # lattice spacing a of the triangular lattice, in pixels
SIGMA_PX = 1.0      # standard deviation of the Gaussian blob drawn for each point, in pixels
HARDRF_DEPTH = 32   # number of residual blocks of the hard-receptive-field CNN (fixed for all R)

FAMILIES = ("TF", "TR", "FIB", "PEN", "RSA", "POI", "GRF", "PENR", "MTF")   # see context/NOTATION.md
OBJECTIVES = ("fm", "ddpm")
PREDICTIONS = {"fm": ("v",), "ddpm": ("eps", "x0")}
SAMPLERS = {"fm": ("heun", "euler"), "ddpm": ("ancestral", "ddim")}
MODELS = ("hardrf", "unet", "hybrid", "dit")


def hardrf_receptive_field(n_s: int) -> int:
    """Exact receptive field (full width, pixels) of the hard-RF CNN with n_s 3x3 blocks.

    The network works on a 2x pixel-unshuffled image: one pixel of the inner grid covers 2x2
    input pixels. Each 3x3 conv widens the field by 2 inner pixels, so after n_s of them the field
    is (2 n_s + 1) inner pixels = 2 (2 n_s + 1) = 4 n_s + 2 input pixels.
    """
    return 4 * n_s + 2


# ---------------------------------------------------------------------------------------------
# Size-dependent choices
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Geometry:
    size: int                          # image side, pixels
    n_s_grid: tuple[int, ...]          # values of n_s tested; R = 4 n_s + 2
    window_sizes: tuple[int, ...]      # window sides L (px) for the windowed Bragg coherence
    calib_domains_a: tuple[float, ...] # mosaic domain sizes D used for calibration, in units of a
    unet_channel_mult: tuple[int, ...] # channel multipliers of the reference U-Net per level
    batch: int                         # training batch size
    a_px: float = A_PX
    sigma_px: float = SIGMA_PX

    @property
    def box_a(self) -> float:
        """Side of the image in units of a."""
        return self.size / self.a_px

    @property
    def r_grid(self) -> tuple[int, ...]:
        """Receptive fields (px) tested at this size."""
        return tuple(hardrf_receptive_field(n) for n in self.n_s_grid)

    @property
    def density(self) -> float:
        """Number of points per px^2, the same for every family: 2 / (sqrt(3) a^2)."""
        return 2.0 / (3.0 ** 0.5 * self.a_px ** 2)


_GEOMETRIES = {
    64: Geometry(
        size=64,
        n_s_grid=(2, 4, 8, 16),                 # R = 10, 18, 34, 66 px
        window_sizes=(8, 12, 16, 24, 32, 48, 64),
        calib_domains_a=(2, 3, 4, 6, 8),
        unet_channel_mult=(1, 2, 4),
        batch=128,
    ),
    128: Geometry(
        size=128,
        n_s_grid=(2, 4, 8, 16, 32),             # R = 10, 18, 34, 66, 130 px
        window_sizes=(12, 16, 24, 32, 48, 64, 96, 128),
        calib_domains_a=(2, 3, 4, 6, 8, 12, 16),
        unet_channel_mult=(1, 2, 4, 4),
        batch=64,
    ),
}


def geometry(size: int) -> Geometry:
    """All size-dependent settings for an image of side ``size`` (64 or 128)."""
    try:
        return _GEOMETRIES[size]
    except KeyError:
        raise ValueError(f"image size must be one of {sorted(_GEOMETRIES)}, got {size}") from None


# ---------------------------------------------------------------------------------------------
# One training run
# ---------------------------------------------------------------------------------------------


@dataclass
class RunCfg:
    """Everything needed to train, sample and evaluate one model."""

    family: str                 # training data, one of FAMILIES
    size: int                   # image side, 64 or 128
    objective: str              # "fm" (flow matching) or "ddpm"
    pred: str                   # what the network predicts: "v" (fm), "eps" or "x0" (ddpm)
    model: str                  # "hardrf", "unet", "hybrid" or "dit"
    n_s: int = 0                # number of 3x3 blocks (hard-RF and hybrid only)
    seed: int = 0
    steps: int = 30_000         # optimizer steps
    lr: float = 3e-4
    ema: float = 0.9995         # decay of the exponential moving average of the weights
    width: int = 64             # channels of the hard-RF CNN
    sampler: str = ""           # default: first sampler of the objective
    sample_steps: int = 0       # default: 50 (heun), 200 (euler), 250 (ancestral), 50 (ddim)
    batch: int = 0              # default: geometry(size).batch
    extra: dict = field(default_factory=dict)  # free-form options, logged but not interpreted

    def __post_init__(self) -> None:
        if self.family not in FAMILIES:
            raise ValueError(f"unknown family {self.family!r}")
        geometry(self.size)  # validates the size
        if self.objective not in OBJECTIVES:
            raise ValueError(f"unknown objective {self.objective!r}")
        if self.pred not in PREDICTIONS[self.objective]:
            raise ValueError(f"{self.objective} cannot predict {self.pred!r}")
        if self.model not in MODELS:
            raise ValueError(f"unknown model {self.model!r}")
        if self.model in ("hardrf", "hybrid") and not 1 <= self.n_s <= HARDRF_DEPTH:
            raise ValueError(f"n_s must be in [1, {HARDRF_DEPTH}] for {self.model}")
        if not self.sampler:
            self.sampler = SAMPLERS[self.objective][0]
        if self.sampler not in SAMPLERS[self.objective]:
            raise ValueError(f"{self.objective} has no sampler {self.sampler!r}")
        if not self.sample_steps:
            self.sample_steps = {"heun": 50, "euler": 200, "ancestral": 250, "ddim": 50}[self.sampler]
        if not self.batch:
            self.batch = geometry(self.size).batch

    @property
    def geometry(self) -> Geometry:
        return geometry(self.size)

    @property
    def receptive_field(self) -> int | None:
        """Exact receptive field in px for hard-RF models, None for global models."""
        return hardrf_receptive_field(self.n_s) if self.model == "hardrf" else None

    @property
    def name(self) -> str:
        """Run name, e.g. ``TR_hrf18_fm-v_64_s0``."""
        tag = {"hardrf": f"hrf{self.receptive_field}", "unet": "unet",
               "hybrid": f"hyb{hardrf_receptive_field(self.n_s)}", "dit": "dit"}[self.model]
        return f"{self.family}_{tag}_{self.objective}-{self.pred}_{self.size}_s{self.seed}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RunCfg":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    def save(self, path: str | Path, git_hash: str | None = None) -> None:
        d = self.to_dict()
        d["git_hash"] = git_hash
        d["name"] = self.name
        Path(path).write_text(json.dumps(d, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "RunCfg":
        return cls.from_dict(json.loads(Path(path).read_text()))


# ---------------------------------------------------------------------------------------------
# Wave files: configs/<wave>.tsv, one run per line
# ---------------------------------------------------------------------------------------------

_INT_FIELDS = {"size", "n_s", "seed", "steps", "width", "sample_steps", "batch"}
_FLOAT_FIELDS = {"lr", "ema"}


def read_wave(path: str | Path) -> list[RunCfg]:
    """Parse a tab-separated wave file (header line, then one run per line; '#' lines skipped).

    Empty cells mean "use the default". Unknown columns go into ``extra``.
    """
    lines = [l for l in Path(path).read_text().splitlines() if l.strip() and not l.startswith("#")]
    runs = []
    known = {f.name for f in fields(RunCfg)}
    for row in csv.DictReader(lines, delimiter="\t"):
        kwargs, extra = {}, {}
        for k, v in row.items():
            if v is None or v == "":
                continue
            if k in _INT_FIELDS:
                kwargs[k] = int(v)
            elif k in _FLOAT_FIELDS:
                kwargs[k] = float(v)
            elif k in known:
                kwargs[k] = v
            else:
                extra[k] = v
        runs.append(RunCfg(**kwargs, extra=extra))
    return runs

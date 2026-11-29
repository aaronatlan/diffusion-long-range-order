"""Training loop (scripts/train.py is the command-line entry point).

What one run does
-----------------
runs/<name>/ holds everything about one model (RunCfg.name, e.g. TF_hrf34_fm-v_128_s0):
    config.json        the RunCfg + git hash (reproducibility)
    last.pt            full checkpoint, rewritten every `ckpt_every` steps and on a signal
    ema_<step>.pt      EMA weights at 5000, 10000, 20000, 30000 steps (sampling uses EMA weights)
    log.csv            step, train loss, val loss, learning rate, gradient norm, seconds per step

One step: draw a batch of training images, rotate each by 180 degrees with probability 1/2,
compute the objective's loss (objectives.py), backpropagate, clip the gradient norm at 1, take an
AdamW step, update the EMA.

Choices
-------
- AdamW (6.7960 lec 2: Adam; no weight decay here, weight_decay = 0), lr 3e-4 with a linear
  warm-up over the first 1000 steps (as in GPT-1, optional reading of lec 12): at initialisation
  Adam's second-moment estimates rest on very few gradients and the first updates can be too
  large; the warm-up keeps them small.
- Gradient clipping at norm 1 (6.7960 lec 2): diffusion losses have rare very large gradients
  (tiny noise levels); clipping keeps one bad batch from destroying the weights.
- EMA of the weights, decay 0.9995 (half-life ln 2 / 0.0005 ~ 1400 steps):
  theta_ema <- d theta_ema + (1 - d) theta, the same moving average of weights as the momentum
  encoder of 6.7960 lec 9. Averaging the last iterates of SGD reduces the noise of the final
  weights (Polyak averaging); for diffusion models it visibly improves samples.
  EMA warm-up: the decay at step n is min(0.9995, (1 + n) / (10 + n)). Without it, after 3000
  steps the EMA would still carry e^(-1.5) ~ 22 % of the initial weights (whose output is 0), and
  short runs (the smoke test, the 5k snapshot) would be judged on a damaged model. The warm-up
  reaches 0.9995 around n = 18000, so 30k-step runs are barely affected.
- bf16 autocast on CUDA only (L40S/H100 have bf16 units: ~2x faster, half the memory, same range
  as float32 so no loss scaling). On MPS and CPU we stay in float32.
- 180 degree rotation (data augmentation, 6.7960 lec 7): every family is statistically invariant under it (the lattice and the
  Penrose / Fibonacci patterns have this symmetry; random translations are drawn anyway), so it
  doubles the effective data without changing the distribution. 90 degrees would not be allowed:
  it changes the fixed orientation of TF.
- Held-out loss every `val_every` steps on 4 fixed batches of the held-out split with fixed noise:
  a training loss that keeps falling while the held-out one rises would mean memorization.

Resuming exactly (preemptible nodes)
------------------------------------
last.pt contains the model, the EMA, the optimizer state (Adam moments), the step, and the states
of every random generator (data indices, augmentation and noise). Resuming from it continues the
very same run: a test checks that 2 x 10 steps with a restart in the middle give the same weights,
bit for bit, as 20 steps in one go.
Signals: Slurm sends SIGTERM when it preempts a job and, with `--signal=B:USR1@120`, SIGUSR1 two
minutes before the time limit. The handler only sets a flag; the loop sees it after the current
step, writes last.pt and exits with code EXIT_RESUME (the sbatch script then requeues the job).
Writing the checkpoint from inside the handler could save a half-updated model.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from . import data as DATA
from . import objectives as O
from .config import RunCfg
from .models import build

RUNS_DIR = Path(__file__).resolve().parents[2] / "runs"
EXIT_RESUME = 3
EMA_SNAPSHOTS = (5_000, 10_000, 20_000, 30_000)
WARMUP = 1_000


def device() -> str:
    """cuda, then mps, then cpu (from the research code, reseau-neurones/nn_train2.py)."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       cwd=Path(__file__).parent, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


class Batches:
    """Random batches of a uint8 dataset (memory-mapped), as float tensors in [-1, 1]."""

    def __init__(self, arr: np.ndarray, batch: int, seed: int):
        self.arr, self.batch = arr, batch
        self.rng = np.random.default_rng(seed)

    def next(self) -> torch.Tensor:
        idx = np.sort(self.rng.integers(0, len(self.arr), self.batch))   # sorted: faster mmap reads
        x = torch.from_numpy(np.asarray(self.arr[idx], dtype=np.float32)) / 127.5 - 1.0
        flip = torch.from_numpy(self.rng.random(self.batch) < 0.5)
        x = torch.where(flip[:, None, None], x.flip(-1, -2), x)       # 180 degree rotation
        return x[:, None]                                              # (B, 1, S, S)


def ema_decay(step: int, base: float) -> float:
    """EMA decay used at (0-based) step ``step``, with warm-up."""
    return min(base, (1 + step) / (10 + step))


def lr_at(step: int, base: float) -> float:
    return base * min(1.0, (step + 1) / WARMUP)


def _rng_state(batches: Batches) -> dict:
    st = {"torch": torch.get_rng_state(), "numpy_batches": batches.rng.bit_generator.state,
          "python": random.getstate()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng_state(st: dict, batches: Batches) -> None:
    torch.set_rng_state(st["torch"])
    batches.rng.bit_generator.state = st["numpy_batches"]
    random.setstate(st["python"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def _save_atomic(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


class _Stop:
    flag = False

    @classmethod
    def handler(cls, signum, frame):
        cls.flag = True


def train(cfg: RunCfg, run_dir: Path | None = None, data_root: Path = DATA.DATA_DIR,
          dev: str | None = None, ckpt_every: int = 1000, log_every: int = 100,
          val_every: int = 2000, max_steps_this_call: int | None = None) -> Path:
    """Train (or resume) one run. Returns the run directory.

    max_steps_this_call stops after that many steps as if a signal had arrived (used by tests).
    """
    dev = dev or device()
    run_dir = Path(run_dir) if run_dir else RUNS_DIR / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)

    net = build(cfg).to(dev)
    ema = build(cfg).to(dev)
    ema.load_state_dict(net.state_dict())
    ema.requires_grad_(False)
    obj = O.make(cfg.objective, cfg.pred)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=0.0)
    batches = Batches(DATA.load(cfg.family, cfg.size, "train", root=data_root), cfg.batch, cfg.seed)
    val = DATA.load(cfg.family, cfg.size, "val", root=data_root)

    step = 0
    ck = run_dir / "last.pt"
    if ck.exists():
        # map_location="cpu": the random-generator states must stay CPU byte tensors (a GPU copy
        # makes torch.set_rng_state fail; bug of 2026-11-28 on every preempted run). The model,
        # EMA and optimizer states are copied to the device by load_state_dict.
        state = torch.load(ck, map_location="cpu", weights_only=False)
        net.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"])
        step = state["step"]
        _set_rng_state(state["rng"], batches)
        print(f"resumed {cfg.name} at step {step}", flush=True)
    else:
        cfg.save(run_dir / "config.json", git_hash=git_hash())

    # held-out batches with fixed noise, built from their own generator (does not touch the
    # training random streams, so resuming stays exact)
    g = torch.Generator().manual_seed(12345)
    vidx = torch.randperm(len(val), generator=g)[:4 * cfg.batch].sort().values.numpy()
    vx = torch.from_numpy(np.asarray(val[vidx], dtype=np.float32))[:, None] / 127.5 - 1.0

    def val_loss() -> float:
        net.eval()
        tot = 0.0
        # the validation noise comes from its own generator, reseeded each time (same noise at
        # every evaluation) and never from the global streams, so resuming stays exact
        gen = torch.Generator().manual_seed(54321)
        with torch.no_grad(), _autocast(dev):
            for i in range(0, len(vx), cfg.batch):
                tot += obj.loss(net, vx[i:i + cfg.batch].to(dev), gen=gen).item()
        net.train()
        return tot / math.ceil(len(vx) / cfg.batch)

    _Stop.flag = False
    old = {s: signal.signal(s, _Stop.handler) for s in (signal.SIGUSR1, signal.SIGTERM)}
    log_path = run_dir / "log.csv"
    new_log = not log_path.exists()
    logf = open(log_path, "a", newline="")
    log = csv.writer(logf)
    if new_log:
        log.writerow(["step", "loss", "val_loss", "lr", "grad_norm", "sec_per_step"])

    done_this_call, acc, t0 = 0, [], time.time()
    net.train()
    try:
        while step < cfg.steps:
            for pg in opt.param_groups:
                pg["lr"] = lr_at(step, cfg.lr)
            x0 = batches.next().to(dev, non_blocking=True)
            with _autocast(dev):
                loss = obj.loss(net, x0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                d = ema_decay(step, cfg.ema)
                for pe, p in zip(ema.parameters(), net.parameters()):
                    pe.lerp_(p, 1.0 - d)                     # pe = d pe + (1 - d) p
            step += 1
            done_this_call += 1
            acc.append(loss.item())
            if step % log_every == 0 or step == cfg.steps:
                vl = val_loss() if (step % val_every == 0 or step == cfg.steps) else ""
                log.writerow([step, f"{np.mean(acc):.6f}", f"{vl:.6f}" if vl != "" else "",
                              f"{lr_at(step - 1, cfg.lr):.2e}", f"{float(gn):.3f}",
                              f"{(time.time() - t0) / len(acc):.4f}"])
                logf.flush()
                acc, t0 = [], time.time()
            if step in EMA_SNAPSHOTS or step == cfg.steps:
                _save_atomic({"ema": ema.state_dict(), "step": step, "cfg": cfg.to_dict()},
                             run_dir / f"ema_{step}.pt")
            stop = _Stop.flag or (max_steps_this_call and done_this_call >= max_steps_this_call)
            if step % ckpt_every == 0 or step == cfg.steps or stop:
                _save_atomic({"model": net.state_dict(), "ema": ema.state_dict(),
                              "opt": opt.state_dict(), "step": step,
                              "rng": _rng_state(batches), "cfg": cfg.to_dict()}, ck)
            if stop and step < cfg.steps:
                print(f"stopping at step {step} (signal or step budget), last.pt written", flush=True)
                raise SystemExit(EXIT_RESUME)
    finally:
        logf.close()
        for s, h in old.items():
            signal.signal(s, h)
    (run_dir / "DONE").write_text(json.dumps({"step": step, "git_hash": git_hash()}))
    return run_dir


def _autocast(dev: str):
    if dev == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)

import os
import signal

import numpy as np
import pytest
import torch

from lro import data as DATA
from lro import training as TR
from lro.config import RunCfg


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    DATA.generate("TF", 64, "train", 64, root=root)
    DATA.generate("TF", 64, "val", 16, root=root)
    return root


def cfg(steps=20, objective="fm"):
    return RunCfg(family="TF", size=64, objective=objective, pred="v" if objective == "fm" else "eps",
                  model="hardrf", n_s=1, steps=steps, width=8, batch=4)


def weights(path):
    st = torch.load(path, weights_only=False)
    return st["model"], st["ema"]


@pytest.mark.parametrize("objective", ["fm", "ddpm"])
def test_resume_is_bit_exact(tmp_path, data_root, objective):
    TR.train(cfg(objective=objective), tmp_path / "a", data_root, dev="cpu", log_every=5, val_every=10)
    with pytest.raises(SystemExit) as e:
        TR.train(cfg(objective=objective), tmp_path / "b", data_root, dev="cpu", log_every=5,
                 val_every=10, max_steps_this_call=7)
    assert e.value.code == TR.EXIT_RESUME
    TR.train(cfg(objective=objective), tmp_path / "b", data_root, dev="cpu", log_every=5, val_every=10)
    for wa, wb in zip(weights(tmp_path / "a" / "last.pt"), weights(tmp_path / "b" / "last.pt")):
        assert all(torch.equal(wa[k], wb[k]) for k in wa)
    for f in ("config.json", "log.csv", "DONE", "ema_20.pt"):
        assert (tmp_path / "a" / f).exists()


def test_signal_writes_checkpoint_and_exits(tmp_path, data_root, monkeypatch):
    orig, calls = TR.Batches.next, {"n": 0}

    def next_and_signal(self):
        calls["n"] += 1
        if calls["n"] == 4:
            os.kill(os.getpid(), signal.SIGUSR1)       # as Slurm before the time limit
        return orig(self)

    monkeypatch.setattr(TR.Batches, "next", next_and_signal)
    with pytest.raises(SystemExit) as e:
        TR.train(cfg(), tmp_path, data_root, dev="cpu")
    assert e.value.code == TR.EXIT_RESUME
    assert torch.load(tmp_path / "last.pt", weights_only=False)["step"] == 4


def test_augmentation_is_a_180_degree_rotation(data_root):
    arr = DATA.load("TF", 64, "train", root=data_root)
    b = TR.Batches(arr, 32, seed=0)
    rng = np.random.default_rng(0)
    idx = np.sort(rng.integers(0, len(arr), 32))
    x = b.next()[:, 0]
    orig = torch.from_numpy(np.asarray(arr[idx], dtype=np.float32)) / 127.5 - 1
    rot = orig.flip(-1, -2)
    same = [torch.equal(x[i], orig[i]) for i in range(32)]
    turned = [torch.equal(x[i], rot[i]) for i in range(32)]
    assert all(s or t for s, t in zip(same, turned)) and 5 < sum(turned) < 27
    assert x.min() >= -1 and x.max() <= 1


def test_ema_follows_the_definition(tmp_path, data_root):
    """After one step: theta_ema = d theta_0 + (1 - d) theta_1, with the warm-up decay d = 1/10."""
    c = cfg(steps=1)
    TR.train(c, tmp_path, data_root, dev="cpu")
    st = torch.load(tmp_path / "last.pt", weights_only=False)
    torch.manual_seed(c.seed)                    # same construction as in train()
    from lro.models import build
    init = build(c).state_dict()
    # at step 1 only the head moves: it starts at zero, so no gradient reaches the layers below yet
    for k in ("head.weight", "head.bias"):
        d = TR.ema_decay(0, c.ema)
        assert d == pytest.approx(0.1)
        expected = d * init[k] + (1 - d) * st["model"][k]
        assert torch.allclose(st["ema"][k], expected, atol=1e-7)
        assert not torch.equal(st["model"][k], init[k])      # the step did move the model


def test_ema_decay_warms_up_to_its_base_value():
    assert TR.ema_decay(0, 0.9995) == pytest.approx(0.1)
    assert TR.ema_decay(1000, 0.9995) == pytest.approx(1001 / 1010)
    assert TR.ema_decay(30_000, 0.9995) == 0.9995


@pytest.mark.skipif(not torch.backends.mps.is_available() and not torch.cuda.is_available(),
                    reason="needs a GPU device to reproduce")
def test_resume_on_a_gpu_device(tmp_path, data_root):
    """Regression (2026-11-28): resuming on a GPU loaded the RNG states onto the GPU and
    torch.set_rng_state failed, so every preempted run crashed on restart."""
    dev = "cuda" if torch.cuda.is_available() else "mps"
    with pytest.raises(SystemExit):
        TR.train(cfg(), tmp_path, data_root, dev=dev, max_steps_this_call=3)
    TR.train(cfg(), tmp_path, data_root, dev=dev)           # must resume without error
    assert torch.load(tmp_path / "last.pt", weights_only=False)["step"] == 20

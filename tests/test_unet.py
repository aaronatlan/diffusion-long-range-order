import pytest
import torch

from lro import objectives as O
from lro.config import RunCfg
from lro.models import build
from lro.models.hardrf import n_params
from lro.models.unet import UNet


def random_unet(size=64, seed=0):
    torch.manual_seed(seed)
    m = UNet(size).double()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))     # wake up the zero-initialised convs
    return m.eval()


@pytest.mark.parametrize("size", [64, 128])
def test_shape_and_zero_output_at_init(size):
    m = UNet(size)
    out = m(torch.randn(2, 1, size, size), torch.rand(2))
    assert out.shape == (2, 1, size, size) and torch.count_nonzero(out) == 0


def test_receptive_field_is_global():
    m = random_unet()
    x = torch.randn(1, 1, 64, 64, dtype=torch.float64, requires_grad=True)
    m(x, torch.tensor([0.5], dtype=torch.float64))[0, 0, 32, 32].backward()
    g = x.grad[0, 0].abs()
    assert g[0, 0] > 0 and g[63, 63] > 0 and (g > 0).float().mean() == 1.0


def test_samples_of_a_batch_do_not_interact():
    m = random_unet()
    x = torch.randn(3, 1, 64, 64, dtype=torch.float64)
    s = torch.rand(3, dtype=torch.float64)
    x2 = x.clone(); x2[1:] = torch.randn(2, 1, 64, 64, dtype=torch.float64)
    with torch.no_grad():
        assert torch.allclose(m(x, s)[0], m(x2, s)[0], atol=1e-12)   # GroupNorm: per sample


def test_factory_and_size():
    cfg = RunCfg(family="TR", size=128, objective="fm", pred="v", model="unet")
    m = build(cfg)
    assert isinstance(m, UNet) and cfg.name == "TR_unet_fm-v_128_s0"
    assert 5e6 < n_params(m) < 8e6           # ~3x the hard-RF CNN, see unet.py


@pytest.mark.parametrize("objective", ["fm", "ddpm"])
def test_loss_backpropagates(objective):
    torch.manual_seed(0)
    m, obj = UNet(64), O.make(objective)
    obj.loss(m, torch.rand(2, 1, 64, 64) * 2 - 1).backward()
    assert m.out.weight.grad.abs().sum() > 0

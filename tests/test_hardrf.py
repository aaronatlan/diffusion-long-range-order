"""Locality of the hard-RF CNN, bit for bit. Run before every training wave."""
import pytest
import torch

from lro.config import hardrf_receptive_field
from lro.models.hardrf import HardRF, n_params

S = 64


def random_model(n_s, width=16, depth=6, seed=0):
    """Small model with every weight random (the zero init would make locality trivial)."""
    torch.manual_seed(seed)
    m = HardRF(n_s, width=width, depth=max(depth, n_s)).double()
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.3)
    return m.eval()


def window(p, n_s):
    """Input pixels (1D) an output pixel p can depend on: its 2x2 block +- n_s inner pixels."""
    b = p // 2
    return 2 * (b - n_s), 2 * (b + n_s) + 1          # inclusive


@pytest.mark.parametrize("n_s", [0, 1, 2, 4])
@pytest.mark.parametrize("p", [(30, 31), (31, 30), (33, 34)])   # both parities
def test_dependency_window_is_exactly_R(n_s, p):
    m = random_model(n_s)
    x = torch.randn(1, 1, S, S, dtype=torch.float64, requires_grad=True)
    s = torch.tensor([0.3], dtype=torch.float64)
    m(x, s)[0, 0, p[0], p[1]].backward()
    nz = x.grad[0, 0].abs() > 0
    rows = torch.nonzero(nz.any(dim=1)).flatten()
    cols = torch.nonzero(nz.any(dim=0)).flatten()
    R = hardrf_receptive_field(n_s)
    assert rows.max() - rows.min() + 1 == R and cols.max() - cols.min() + 1 == R
    assert (rows.min().item(), rows.max().item()) == window(p[0], n_s)
    assert (cols.min().item(), cols.max().item()) == window(p[1], n_s)


@pytest.mark.parametrize("n_s", [1, 3])
def test_outside_window_changes_nothing_bit_for_bit(n_s):
    m = random_model(n_s)
    s = torch.tensor([0.7], dtype=torch.float64)
    x = torch.randn(1, 1, S, S, dtype=torch.float64)
    p = (21, 40)
    (r0, r1), (c0, c1) = window(p[0], n_s), window(p[1], n_s)
    y = torch.randn_like(x) * 5                       # everything outside the window replaced
    y[..., r0:r1 + 1, c0:c1 + 1] = x[..., r0:r1 + 1, c0:c1 + 1]
    with torch.no_grad():
        assert torch.equal(m(x, s)[0, 0, p[0], p[1]], m(y, s)[0, 0, p[0], p[1]])
        # and one pixel just inside the window does change it
        z = x.clone(); z[..., r0, c0] += 1.0
        assert not torch.equal(m(x, s)[0, 0, p[0], p[1]], m(z, s)[0, 0, p[0], p[1]])


def test_samples_of_a_batch_do_not_interact():
    m = random_model(2)
    x = torch.randn(4, 1, S, S, dtype=torch.float64)
    s = torch.rand(4, dtype=torch.float64)
    x2 = x.clone(); x2[1:] = torch.randn(3, 1, S, S, dtype=torch.float64)
    with torch.no_grad():
        assert torch.equal(m(x, s)[0], m(x2, s)[0])


def test_no_spatial_normalization():
    m = HardRF(8)
    bad = (torch.nn.BatchNorm2d, torch.nn.GroupNorm, torch.nn.InstanceNorm2d, torch.nn.LayerNorm)
    assert not any(isinstance(mod, bad) for mod in m.modules())


def test_output_shape_and_zero_init():
    m = HardRF(4)
    x = torch.randn(2, 1, 128, 128)
    out = m(x, torch.rand(2))
    assert out.shape == x.shape and torch.count_nonzero(out) == 0   # head initialised to zero


def test_parameter_count_comparable_across_R():
    counts = {n: n_params(HardRF(n)) for n in (2, 4, 8, 16, 32)}
    assert 1.4e6 < min(counts.values()) and max(counts.values()) < 2.6e6

import numpy as np
import pytest
import torch
import torch.nn as nn

from lro import objectives as O
from lro.config import hardrf_receptive_field
from lro.models import rf
from lro.models.hardrf import HardRF


def random_hardrf(n_s):
    torch.manual_seed(0)
    m = HardRF(n_s, width=16, depth=max(6, n_s))
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.3)
    return m


@pytest.mark.parametrize("n_s", [1, 3, 6])
@pytest.mark.parametrize("objective", ["fm", "ddpm"])
def test_hardrf_effective_field_never_exceeds_R(n_s, objective):
    net, obj = random_hardrf(n_s), O.make(objective)
    x0 = torch.rand(3, 1, 64, 64) * 2 - 1
    jac = rf.mean_abs_jacobian(net, obj, x0, snr=1.0)
    R = hardrf_receptive_field(n_s)
    assert rf.effective_width(jac, 1.0) <= R + 1
    assert rf.effective_width(jac, 0.9) <= rf.effective_width(jac, 1.0)


class BoxFilterFM(nn.Module):
    """A 'network' whose x0_hat is a box blur of width w of x_t: for flow matching,
    x0_hat = x_t + (1 - t) v, so v = (blur(x_t) - x_t) / (1 - t)."""

    def __init__(self, w):
        super().__init__()
        self.w = w

    def forward(self, x, t):
        blur = nn.functional.avg_pool2d(x, self.w, stride=1, padding=self.w // 2,
                                        count_include_pad=False)
        return (blur - x) / (1 - t)[:, None, None, None]


def test_known_filter_gives_the_expected_width():
    w = 11
    jac = rf.mean_abs_jacobian(BoxFilterFM(w), O.make("fm"), torch.zeros(2, 1, 64, 64), snr=1.0)
    assert rf.effective_width(jac, 1.0) == w
    # mass of a centred k x k square of a w x w box = (k / w)^2 >= 0.9 -> k >= 10.4 -> k = 11
    assert rf.effective_width(jac, 0.9) == 11
    assert rf.effective_width(jac, 0.5) == 9          # (9/11)^2 = 0.67 >= 0.5 > (7/11)^2 = 0.40


def test_snr_grid_matches_fm_times():
    assert [round(O.t_fm_of_snr(s), 6) for s in rf.snr_grid()] == list(rf.FM_TIMES)


def test_effective_rf_output_shapes():
    out = rf.effective_rf(random_hardrf(2), O.make("fm"), torch.rand(2, 1, 32, 32) * 2 - 1,
                          snrs=[0.5, 4.0])
    assert len(out["R_eff_90"]) == 2 and out["maps"][0].shape == (32, 32)

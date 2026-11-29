import pytest

from lro import config as C


@pytest.mark.parametrize("size", [64, 128])
def test_geometry_consistent(size):
    g = C.geometry(size)
    # every tested receptive field fits in the fixed depth of the hard-RF CNN
    assert max(g.n_s_grid) <= C.HARDRF_DEPTH
    # receptive fields strictly increase and the largest covers (almost) the whole image
    assert list(g.r_grid) == sorted(set(g.r_grid))
    assert g.r_grid[-1] >= size
    # the measurement windows never exceed the image
    assert max(g.window_sizes) <= size
    # same physics at both sizes
    assert g.a_px == C.A_PX and g.sigma_px == C.SIGMA_PX


def test_receptive_field_formula():
    assert [C.hardrf_receptive_field(n) for n in (2, 4, 8, 16, 32)] == [10, 18, 34, 66, 130]


def test_bad_size():
    with pytest.raises(ValueError):
        C.geometry(96)


def test_runcfg_defaults_and_name():
    cfg = C.RunCfg(family="TR", size=64, objective="fm", pred="v", model="hardrf", n_s=4)
    assert cfg.sampler == "heun" and cfg.sample_steps == 50 and cfg.batch == 128
    assert cfg.receptive_field == 18
    assert cfg.name == "TR_hrf18_fm-v_64_s0"
    ddpm = C.RunCfg(family="TF", size=128, objective="ddpm", pred="eps", model="unet")
    assert ddpm.sampler == "ancestral" and ddpm.sample_steps == 250 and ddpm.batch == 64
    assert ddpm.receptive_field is None


@pytest.mark.parametrize("bad", [
    dict(family="XX", size=64, objective="fm", pred="v", model="unet"),
    dict(family="TF", size=64, objective="fm", pred="eps", model="unet"),     # fm predicts v
    dict(family="TF", size=64, objective="ddpm", pred="eps", model="hardrf"),  # n_s missing
    dict(family="TF", size=64, objective="ddpm", pred="eps", model="unet", sampler="heun"),
])
def test_runcfg_rejects(bad):
    with pytest.raises(ValueError):
        C.RunCfg(**bad)


def test_save_load_roundtrip(tmp_path):
    cfg = C.RunCfg(family="PEN", size=128, objective="ddpm", pred="eps", model="hardrf", n_s=8,
                   seed=3, extra={"note": "x"})
    cfg.save(tmp_path / "config.json", git_hash="abc123")
    assert C.RunCfg.load(tmp_path / "config.json") == cfg


def test_read_wave(tmp_path):
    p = tmp_path / "w.tsv"
    p.write_text(
        "# comment\n"
        "family\tsize\tobjective\tpred\tmodel\tn_s\tseed\tnote\n"
        "TF\t64\tfm\tv\thardrf\t2\t0\tdecisive\n"
        "TR\t128\tddpm\teps\tunet\t\t1\t\n"
    )
    runs = C.read_wave(p)
    assert [r.name for r in runs] == ["TF_hrf10_fm-v_64_s0", "TR_unet_ddpm-eps_128_s1"]
    assert runs[0].extra == {"note": "decisive"}

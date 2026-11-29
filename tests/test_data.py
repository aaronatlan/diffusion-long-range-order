import json

import numpy as np
import pytest

from lro import data as DATA


@pytest.mark.parametrize("workers", [1, 2])
def test_generate_shape_dtype_and_metadata(tmp_path, workers):
    p = DATA.generate("TF", 64, "train", 10, seed=0, workers=workers, root=tmp_path, chunk=4)
    arr = DATA.load("TF", 64, "train", root=tmp_path)
    assert arr.shape == (10, 64, 64) and arr.dtype == np.uint8
    assert arr.max() == 255                                   # blobs reach peak 1
    meta = json.loads(p.with_suffix(".json").read_text())
    assert meta["n"] == 10 and meta["points_per_image_mean"] > 100
    assert not p.with_suffix(".tmp.npy").exists()


def test_reproducible_and_independent_of_workers(tmp_path):
    a = DATA.generate("PEN", 64, "train", 6, seed=0, workers=1, root=tmp_path / "a", chunk=2)
    b = DATA.generate("PEN", 64, "train", 6, seed=0, workers=3, root=tmp_path / "b", chunk=4)
    assert np.array_equal(np.load(a), np.load(b))


def test_train_and_val_differ(tmp_path):
    DATA.generate("TR", 64, "train", 4, root=tmp_path)
    DATA.generate("TR", 64, "val", 4, root=tmp_path)
    tr, va = DATA.load("TR", 64, "train", root=tmp_path), DATA.load("TR", 64, "val", root=tmp_path)
    assert not any(np.array_equal(t, v) for t in tr for v in va)


def test_missing_dataset_is_explicit(tmp_path):
    with pytest.raises(FileNotFoundError, match="make_data"):
        DATA.load("FIB", 128, "train", root=tmp_path)

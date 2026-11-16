import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from plenoptic_recon import outputs  # noqa: E402
from plenoptic_recon.compare import compare, load_volume  # noqa: E402


def test_json_safe():
    o = {1.5: np.arange(3), "t": torch.tensor([1.0, 2.0]), "s": np.float32(2.5), "l": (1, np.int64(2))}
    s = json.dumps(outputs.json_safe(o))
    d = json.loads(s)
    assert d["1.5"] == [0, 1, 2] and d["t"] == [1.0, 2.0] and d["s"] == 2.5 and d["l"] == [1, 2]


def test_save_never_overwrites(tmp_path):
    x = torch.arange(8, dtype=torch.float32).reshape(2, 2, 2)
    md = {"a": np.arange(2), "recipe": {"name": "n"}}
    p1 = outputs.save_outputs(x, md, str(tmp_path), "nm", save_npy=True, date="2026-01-01")
    p2 = outputs.save_outputs(x, md, str(tmp_path), "nm", date="2026-01-01")
    p3 = outputs.save_outputs(x, md, str(tmp_path), "nm", date="2026-01-01")
    assert [os.path.basename(p) for p in (p1, p2, p3)] == ["nm_2026-01-01.pt", "nm_2026-01-01_1.pt",
                                                          "nm_2026-01-01_2.pt"]
    assert os.path.isfile(tmp_path / "nm_2026-01-01.npy") and os.path.isfile(tmp_path / "nm_2026-01-01.meta.json")
    with open(tmp_path / "nm_2026-01-01.meta.json", encoding="utf-8") as f:
        assert json.load(f)["a"] == [0, 1]
    obj = torch.load(p1)
    assert set(obj) == {"tensor", "metadata"}
    np.testing.assert_array_equal(load_volume(p1), x.numpy())
    np.testing.assert_array_equal(load_volume(str(tmp_path / "nm_2026-01-01.npy")), x.numpy())


def test_load_raw_tensor(tmp_path):
    x = torch.rand(3, 3, 3)
    torch.save(x, tmp_path / "raw.pt")
    np.testing.assert_allclose(load_volume(str(tmp_path / "raw.pt")), x.numpy(), rtol=1e-6)


def test_compare():
    rng = np.random.default_rng(0)
    a = rng.random((20, 20, 20))
    r = compare(a, a, crop=2)
    assert r["corr"] == pytest.approx(1.0) and r["rel_l2"] == 0.0 and r["max_abs"] == 0.0
    r = compare(2 * a + 1, a, crop=2)
    assert r["corr"] == pytest.approx(1.0) and r["rel_l2"] > 0.5
    # crop excludes a corrupted border
    b = a.copy()
    b[:2] = 99.0
    assert compare(b, a, crop=2)["max_abs"] == 0.0
    assert compare(b, a, crop=0)["max_abs"] > 90
    with pytest.raises(ValueError):
        compare(a, a[:10])

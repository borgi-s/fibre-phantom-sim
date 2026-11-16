"""GPU tests: need CUDA + ASTRA (run on the cluster)."""
import copy
import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("yaml")
pytest.importorskip("cv2")

from plenoptic_recon.recipe import RECIPES_DIR, load_recipe  # noqa: E402
from plenoptic_recon.tests.fakedata import make_fake_dataset  # noqa: E402

try:
    import astra  # noqa: F401

    HAVE_ASTRA = True
except Exception:  # pragma: no cover
    HAVE_ASTRA = False

needs_gpu = pytest.mark.skipif(not (torch.cuda.is_available() and HAVE_ASTRA), reason="needs CUDA and ASTRA")


def _tiny_cfg(root):
    cfg = load_recipe(os.path.join(RECIPES_DIR, "smoke_260703.yaml"))
    cfg["data"].update(root=str(root), dataset="", pattern="Image_26_*_Event.txt", img_dir_override=str(root))
    cfg["geometry"].update(grid_n=3, det_shape=[16, 16], det_shape_oversampled=[116, 116],
                           vol_shape=[20, 16, 16], vol_z_offset_pix=0, recon_pixel_size_um=55.0,
                           sod_mm=129.24, sdd_mm=1171.57, source_range_mm=22.0, det_range_mm=177.4)
    cfg["solver"]["n_iter"] = 2
    return cfg


@pytest.mark.cuda
@needs_gpu
def test_smoke_two_iterations_full_path(tmp_path):
    from plenoptic_recon.pipeline import run

    root = tmp_path / "data"
    make_fake_dataset(root)
    pt = run(_tiny_cfg(root), out_dir=str(tmp_path / "out"), name="smoke")
    obj = torch.load(pt)
    assert tuple(obj["tensor"].shape) == (20, 16, 16)
    assert torch.isfinite(obj["tensor"]).all()
    md = obj["metadata"]
    assert md["positions_to_run"] == [0] and md["num_iters"] == 2 and len(md["history"]["loss"]) == 2


@pytest.mark.cuda
@pytest.mark.slow
@needs_gpu
def test_regression_paper(tmp_path):
    if os.environ.get("PLENO_REGRESSION") != "1":
        pytest.skip("set PLENO_REGRESSION=1 to run the full paper reconstruction")
    from plenoptic_recon.compare import compare, load_volume
    from plenoptic_recon.pipeline import run

    cfg = load_recipe(os.path.join(RECIPES_DIR, "paper_260703.yaml"))
    ref = cfg["reference"]
    if not os.path.isfile(ref):
        pytest.skip(f"reference volume not found: {ref}")
    pt = run(copy.deepcopy(cfg), out_dir=str(tmp_path))
    r = compare(load_volume(pt), load_volume(ref), crop=50)
    print(r)
    assert r["corr"] >= 0.99

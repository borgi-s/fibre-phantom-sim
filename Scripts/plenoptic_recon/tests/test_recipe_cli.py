import os
import subprocess
import sys

import pytest

pytest.importorskip("yaml")

from plenoptic_recon import cli  # noqa: E402
from plenoptic_recon.recipe import RECIPES_DIR, load_recipe, plane_name  # noqa: E402

PKG_PARENT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_paper_recipe_values():
    cfg = load_recipe(os.path.join(RECIPES_DIR, "paper_260703.yaml"))
    assert cfg["name"] == "260703_glassfiber_Zpos1_tvz5e3"
    assert cfg["planes"] == [0]
    assert cfg["geometry"]["geom_from_poslog"] is False
    assert cfg["geometry"]["extra_z_distance_voxels"] == [141, 306, 503]
    s = cfg["solver"]
    assert (s["lr"], s["shifts_lr"], s["n_iter"], s["tvz"], s["tvy"], s["tvx"]) == (2e-4, 5e-6, 200, 5e3, 0.0, 0.0)
    assert s["mbp_start"] == 500 and s["mbp_alpha"] == 5e-10 and s["clamp"] == [-1e-5, 100.0]
    assert s["scheduler"] == dict(factor=0.5, patience=5, threshold=1e-6, cooldown=5)


def test_variants():
    a = load_recipe("paper_260703_poslog_travel")
    assert a["geometry"]["geom_from_poslog"] is True
    assert a["geometry"]["sod_mm"] == 129.24  # inherited from defaults
    b = load_recipe("smoke_260703.yaml")
    assert b["solver"]["n_iter"] == 2 and b["planes"] == [0]


def test_plane_name():
    assert plane_name("260703_glassfiber_Zpos1_tvz5e3", [0, 1]) == "260703_glassfiber_Zpos1and2_tvz5e3"
    assert plane_name("260703_glassfiber_Zpos1_tvz5e3", [0, 1, 2, 3]) == "260703_glassfiber_Zpos1and2and3and4_tvz5e3"
    assert plane_name("other", [0, 1]) == "other"


def test_info_cli(capsys):
    rc = cli.main(["info", "--recipe", os.path.join(RECIPES_DIR, "paper_260703.yaml")])
    assert rc == 0
    out = capsys.readouterr().out
    assert "260703_glassfiber_Zpos1_tvz5e3" in out
    assert "441 rays" in out
    assert "magnification" in out


def test_info_module_entry():
    r = subprocess.run([sys.executable, "-m", "plenoptic_recon", "info", "--recipe", "paper_260703"],
                       cwd=PKG_PARENT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert "441 rays" in r.stdout


def test_run_overrides(monkeypatch):
    seen = {}

    def fake_run(cfg, out_dir=None, name=None, device="cuda"):
        seen.update(cfg=cfg, out_dir=out_dir, name=name)

    import plenoptic_recon.pipeline as pl

    monkeypatch.setattr(pl, "run", fake_run)
    cli.main(["run", "--recipe", "paper_260703", "--planes", "0", "1", "--n-iter", "7", "--out", "o",
              "--data-root", "/d"])
    cfg = seen["cfg"]
    assert cfg["planes"] == [0, 1] and cfg["solver"]["n_iter"] == 7 and cfg["data"]["root"] == "/d"
    assert cfg["name"] == "260703_glassfiber_Zpos1and2_tvz5e3" and seen["out_dir"] == "o"


def test_unsigned_exponent_is_coerced(tmp_path):
    p = tmp_path / "r.yaml"
    p.write_text("solver:\n  tvz: 5.0e3\n  lr: 1.0e-3\n", encoding="utf-8")
    cfg = load_recipe(str(p))
    assert cfg["solver"]["tvz"] == 5000.0 and isinstance(cfg["solver"]["tvz"], float)
    assert cfg["solver"]["lr"] == 1e-3

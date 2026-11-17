"""Regression tests for the parametrised lens (python -m pytest tests, ~10 s)."""
import copy
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from temray.lens import LensParams, Pole, ppt_lens, _self_intersects  # noqa: E402
from temray.fem import solve_lens  # noqa: E402
from temray.constants import MU0  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def obj_rect():
    """tem200's rectangular OBJ lens expressed with the template."""
    from temray import tem200
    return LensParams(name="OBJ", z_c=tem200.Z_OBJ, r_bore=3e-3, r_out=80e-3, t_shell=14e-3,
                      h_up=60e-3, h_dn=60e-3, t_plate_up=15e-3, t_plate_dn=15e-3,
                      up=Pole(3e-3, 26e-3, [(26e-3, 45e-3)]), dn=Pole(3e-3, 26e-3, [(26e-3, 45e-3)]),
                      coil_r0=32e-3, coil_r1=62e-3, coil_d_up=43e-3, coil_d_dn=43e-3,
                      r_track=3e-3, margin_z=15e-3, margin_r=25e-3)


def test_ppt_polygon_is_simple():
    P = ppt_lens(80e-3).polygons()["iron"][0]
    assert not _self_intersects(P)
    assert len(P) == 16          # 2 face + 2 flank + 4 window + 2 flank + 2 face + 4 outer


def test_self_intersection_detected():
    sq = np.array([(0, 0), (1, 1), (1, 0), (0, 1)], float)   # bow tie
    assert _self_intersects(sq)


@pytest.mark.parametrize("mutate, msg", [
    (lambda p: setattr(p.up, "flank", [(20e-3, 3e-3), (22e-3, 20e-3)]), "non-decreasing"),  # knee below the face
    (lambda p: setattr(p, "coil_r0", 15e-3), "overlaps the iron"),
    (lambda p: setattr(p.dn, "flank", [(19e-3, 12e-3), (22e-3, 40e-3)]), "reaches into the plate"),
    (lambda p: setattr(p, "r_track", 7e-3), "r_track"),
])
def test_invalid_parameters_rejected(mutate, msg):
    p = copy.deepcopy(ppt_lens(80e-3))
    mutate(p)
    with pytest.raises(ValueError, match=msg):
        p.polygons()


def test_json_roundtrip_keeps_cache_key(tmp_path):
    p = ppt_lens(80e-3, name="PPT", z_c=0.5)
    f = tmp_path / "p.json"
    p.save(f)
    assert LensParams.load(f).key() == p.key()


def test_symmetric_parameters_give_symmetric_field():
    p = ppt_lens(80e-3, name="SYM", z_c=0.0)
    p.dn = Pole(p.up.gap, p.up.r_face, list(p.up.flank))
    p.h_dn, p.t_plate_dn = p.h_up, p.t_plate_up
    t = solve_lens(p, refine=1, cache_dir=None, verbose=False)
    d = np.linspace(0, p.h_up, 500)
    c = t.coef({"SYM": 1.0}, "smooth")
    b1, b2 = t.axis_field(c, -d), t.axis_field(c, d)
    assert np.abs(b1 - b2).max() / b1.max() < 1e-3


def test_ampere_and_rectangular_case_matches_structured_solver():
    from temray import tem200
    if not os.path.exists(os.path.join(ROOT, "cache", "tables_refine2_stride4.npz")):
        pytest.skip("structured reference table not cached")
    ref = [t for t in tem200.get_tables(2.0, 4, cache_dir=os.path.join(ROOT, "cache")) if t.name == "OBJ"][0]
    t = solve_lens(obj_rect(), refine=2, cache_dir=None, verbose=False)
    z = np.linspace(ref.z_lines[0], ref.z_lines[-1], 3001)
    b_ref = ref.axis_field(ref.coef({"OBJ": 1.0}, "smooth"), z)
    b = t.axis_field(t.coef({"OBJ": 1.0}, "smooth"), z)
    assert np.abs(b - b_ref).max() / b_ref.max() < 2e-3
    assert 0.99 < np.trapezoid(b, z) / MU0 < 1.0


def test_per_pole_bore():
    p = ppt_lens(80e-3)
    p.dn.r_bore = 4e-3                       # smaller exit bore
    P = p.polygons()["iron"][0]
    assert not _self_intersects(P)
    assert np.isclose(P[:, 0].min(), 4e-3) and np.isclose(p.rt, 4e-3)
    q = LensParams.from_dict(p.to_dict())
    assert q.dn.r_bore == pytest.approx(4e-3) and q.up.r_bore is None
    assert "r_bore" not in ppt_lens(80e-3).to_dict()["up"]      # unchanged key -> old caches valid
    p.dn.r_bore = 20e-3                      # beyond its pole face
    with pytest.raises(ValueError, match="r_face < bore"):
        p.polygons()


def test_lens_field_function():
    from temray.lens_model import lens_field, PARAMS
    d = ppt_lens(80e-3, name="F", z_c=0.5).to_dict()
    B = lens_field(d, NI=2000, refine=1, cache_dir=None)
    tab = solve_lens(LensParams.from_dict(d), refine=1, cache_dir=None, verbose=False)
    z = np.linspace(0.47, 0.53, 50)
    assert np.allclose(B.axis(z), tab.axis_field(tab.coef({"F": 2000.0}, "smooth"), z))
    br, bz = B(np.array([-1e-3, 1e-3, 1.0]), np.full(3, 0.5))
    assert br[0] == pytest.approx(-br[1]) and np.isnan(bz[2])     # B_r odd in r; NaN outside table
    assert 30e-3 < B.optics(200)["focal_length"] < 40e-3
    keys = {k for k, *_ in PARAMS}
    flat = {x for key in keys for x in key.replace(" ", "").split("/")}
    for k in LensParams.__dataclass_fields__:                    # every input is documented
        if k not in ("up", "dn"):
            assert k in flat, k
    for k in Pole.__dataclass_fields__:
        assert f"up.{k}" in flat and f"dn.{k}" in flat, k

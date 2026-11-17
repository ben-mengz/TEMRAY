"""Backend of the interactive lens designer (gui/server.py)."""
import copy
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "gui"))
import server  # noqa: E402


def default_params():
    d = json.load(open(os.path.join(ROOT, "params", "ppt_lens_80mm.json")))
    d.pop("unit")
    return d


def test_simulate_returns_field_mesh_and_rays():
    r = server.simulate(dict(params=default_params(), beam=dict(n_rays=5, NI=2000), refine=1))
    s = r["summary"]
    assert r["ok"] and 0.17 < s["peak_B"] < 0.20          # run_lens.py: 0.185 T at 2000 A-t
    assert 33 < s["focal_length_mm"] < 37                  # run_lens.py: 35.0 mm
    assert len(r["mesh"]["t"]) == s["elements"]
    assert r["field"]["png"].startswith("data:image/png;base64,")
    assert len(r["rays"]["u_um"]) == 5 and len(r["rays"]["crossings"]) == 4   # axial ray never crosses
    json.dumps(server._finite(r), allow_nan=False, default=float)            # page payload is valid JSON


def test_invalid_geometry_is_reported():
    d = default_params()
    d["coil_r0"] = 15.0                                    # inside the iron
    with pytest.raises(ValueError, match="overlaps the iron"):
        server.simulate(dict(params=d, beam=dict(n_rays=3), refine=1))


def test_probe_matches_axis_field():
    r = server.simulate(dict(params=default_params(), beam=dict(n_rays=3, NI=2000), refine=1))
    s = r["summary"]
    q = server.probe(dict(id=r["solve_id"], r_mm=0.0, z_mm=s["z_peak"], NI=2000))
    assert q["ok"] and abs(q["Bz"] - s["peak_B"]) / s["peak_B"] < 1e-3 and abs(q["Br"]) < 1e-6
    assert not server.probe(dict(id=r["solve_id"], r_mm=1e3, z_mm=0, NI=2000))["ok"]


def test_monitor_added_after_excitation_keeps_field():
    """Regression: Column.add_monitor after set_excitation used to zero the field on rebuild."""
    from temray.lens_model import lens_field
    from temray.source import make_beam
    B = lens_field(dict(default_params(), unit="mm"), NI=2000, refine=1, cache_dir=None)
    _, z0, z1 = B.domain
    rays = make_beam(50, profile="disc", size=2e-3, z=z0)
    zf = B.optics(200)["image_focus_z"]
    a = B.column(z_source=z0, z_end=zf + 1e-4); a.add_monitor("out", zf)        # monitor after excitation
    b = B.column(z_source=z0, z_end=zf + 1e-4)
    b.monitors.append(("out", zf)); b._static = None; b._build()                 # same, built explicitly
    xa = a.trace(dict(rays)).at("out")[0]
    xb = b.trace(dict(rays)).at("out")[0]
    assert np.allclose(xa, xb) and np.abs(xa).max() < 0.5 * np.abs(rays["x"]).max()   # focused, not a drift


def test_ensemble_in_out():
    e = dict(n=500, profile="disc", size_um=3000, angular="parallel", out="focus")
    r = server.simulate(dict(params=default_params(), beam=dict(n_rays=3, NI=2000), refine=1, ensemble=e))
    E = r["ensemble"]
    assert E["n"] == 500 and E["transmission"] == 1.0 and len(E["p_out"]) == 500
    assert abs(E["z_out_mm"] - r["summary"]["image_focus_mm"]) < 1e-9
    assert E["stats_out"]["r_rms_um"] < 0.2 * E["stats_in"]["r_rms_um"]           # beam is focused
    e2 = dict(e, profile="point", angular="cone", alpha_mrad=5, z_in_mm=-80, out="image")
    E2 = server.simulate(dict(params=default_params(), beam=dict(n_rays=3), refine=1, ensemble=e2))["ensemble"]
    assert E2["z_out_mm"] > r["summary"]["z_range_mm"][1] and E2["stats_out"]["r_rms_um"] < 50   # point imaged


def test_make_beam_distributions():
    from temray.source import make_beam
    d = make_beam(20000, profile="disc", size=1e-3, angular="cone", alpha=2e-3, dE_rms=1.0, seed=1)
    r = np.hypot(d["x"], d["y"])
    assert r.max() <= 1e-3 and abs(np.sqrt((r ** 2).mean()) - 1e-3 / np.sqrt(2)) < 1e-5
    th = np.arccos(d["nz"])
    assert th.max() <= 2e-3 + 1e-12 and np.allclose(d["nx"] ** 2 + d["ny"] ** 2 + d["nz"] ** 2, 1)
    assert abs((d["T"] - 200e3).std() - 1.0) < 0.05


def test_ensemble_paths_end_on_detector():
    e = dict(n=300, profile="gaussian", size_um=1000, angular="gaussian", alpha_mrad=1, dE_eV=2,
             out="custom", z_out_mm=60, n_paths=50)
    E = server.simulate(dict(params=default_params(), beam=dict(n_rays=3), refine=1, ensemble=e))["ensemble"]
    P = E["paths"]
    assert len(P["x_mm"]) == 50 and P["z_mm"][0] == pytest.approx(E["z_in_mm"]) and P["z_mm"][-1] == pytest.approx(60)
    for j in range(50):                                   # path end == detector hit of the same electron
        if E["p_out"][j][0] == E["p_out"][j][0]:          # not NaN
            assert P["x_mm"][j][-1] == pytest.approx(E["p_out"][j][0] / 1e3, abs=1e-4)
            assert P["x_mm"][j][0] == pytest.approx(E["p_in"][j][0] / 1e3, abs=1e-4)


def test_trajectory_fan_follows_ensemble():
    """One beam definition: the trajectory fan is built from the ensemble (point source -> fan of angles)."""
    e = dict(n=200, profile="point", angular="cone", alpha_mrad=5, z_in_mm=-80, out="image")
    r = server.simulate(dict(params=default_params(), beam=dict(n_rays=7, NI=2000), refine=1, ensemble=e))
    z, u = r["rays"]["z"], np.array(r["rays"]["u_um"], float)
    assert z[0] == pytest.approx(-80) and np.allclose(u[:, 0], 0)            # all start on the axis at the source
    assert z[-1] >= r["ensemble"]["z_out_mm"]                                # fan reaches the detector
    k = int(np.argmin(np.abs(np.array(z) - r["ensemble"]["z_out_mm"])))
    assert np.nanmax(np.abs(u[:, k])) < 0.05 * np.nanmax(np.abs(u))          # and is re-imaged there


def _bore_crossings(lines, r_max):
    rs = set()
    for L in lines:
        L = np.array(L)
        for (r1, z1), (r2, z2) in zip(L[:-1], L[1:]):
            if (z1 < 0) != (z2 < 0):
                rr = r1 + (r2 - r1) * (0 - z1) / (z2 - z1)
                if rr < r_max:
                    rs.add(round(rr, 2))
    return sorted(rs)


def test_field_lines_resolve_the_bore():
    """Regression: with linear psi levels no field line crossed the bore at the gap centre."""
    d = default_params()
    r1 = server.simulate(dict(params=d, beam=dict(n_rays=3), refine=1.5))
    r2 = server.simulate(dict(params=d, beam=dict(n_rays=3), refine=1.5, flux_density=2))
    c1, c2 = _bore_crossings(r1["flux_lines"], d["r_bore"]), _bore_crossings(r2["flux_lines"], d["r_bore"])
    assert len(c1) >= 6 and len(c2) >= 2 * len(c1) - 2
    assert np.std(np.diff(c1)) < 0.3 * np.mean(np.diff(c1))          # roughly even spacing in r near the axis
    assert len(_bore_crossings(r1["flux_lines_zoom"], d["r_bore"])) >= len(c1)

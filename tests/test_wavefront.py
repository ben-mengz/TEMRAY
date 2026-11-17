"""Wavefront phase (temray/wavefront.py) of a coherent axisymmetric beam through one lens."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from temray.lens import ppt_lens  # noqa: E402
from temray.fem import solve_lens  # noqa: E402
from temray.wavefront import wavefront  # noqa: E402
from temray.source import make_beam  # noqa: E402


@pytest.fixture(scope="module")
def tab():
    return solve_lens(ppt_lens(80e-3, name="L", z_c=0.0), refine=1.5, cache_dir=None, verbose=False)


def test_incoming_point_source_phase_is_the_analytic_sphere(tab):
    w = wavefront(tab, "L", 2000, 200, "point", 10e-3, -0.08)
    assert np.allclose(w["phi_in"], w["phi_in_sphere"], rtol=1e-8, atol=1e-3)


def test_parallel_beam_flat_in_and_consistent_out(tab):
    w = wavefront(tab, "L", 2000, 200, "parallel", 1.5e-3, tab.z_lines[0])
    assert np.abs(w["phi_in"]).max() == 0                       # plane wave
    assert abs(w["defocus"]) < 1e-6                              # paraxial focus agrees with the tracer (< 1 um)
    assert w["Cs"] > 0                                           # round lens: Cs > 0
    w2 = wavefront(tab, "L", 2000, 200, "parallel", 1.5e-3, tab.z_lines[0], n_fan=1601)
    assert w2["Cs"] == pytest.approx(w["Cs"], rel=1e-3)          # converged in the fan density
    w3 = wavefront(tab, "L", 2000, 200, "parallel", 1.5e-3, tab.z_lines[0] - 0.03)
    assert w3["Cs"] == pytest.approx(w["Cs"], rel=1e-3)          # plane wave: input plane position irrelevant


def test_Cs_predicts_the_traced_spot(tab):
    """Independent check: Cs a^3 from the wavefront vs the edge of the spot of a traced ensemble."""
    w = wavefront(tab, "L", 2000, 200, "point", 10e-3, -0.08)
    a_img = abs(w["a_ref"][-1])
    from temray.column import Column
    rays = make_beam(4000, profile="point", angular="cone", alpha=10e-3, z=-0.08, seed=3)
    col = Column([tab], z_source=-0.08, z_end=w["z_ref"] + 1e-4, tube_radius=tab.r_track)
    col.add_monitor("img", w["z_ref"]); col.set_excitation({"L": 2000})
    x, y, *_, ok = col.trace(rays).at("img")
    r_edge = np.hypot(x[ok], y[ok]).max()
    assert r_edge == pytest.approx(w["Cs"] * a_img ** 3, rel=0.1)


def test_probe_ideal_lens_is_the_airy_pattern(tab):
    from temray.wavefront import probe
    w = wavefront(tab, "L", 2000, 200, "parallel", 30e-6, tab.z_lines[0])
    w0 = dict(w); w0["W"] = np.zeros_like(w["W"])                  # aberration-free pupil, at focus
    pr = probe(w0, w["z_ref"], dr_div=200)
    r, I = pr["r_full"], pr["I_full"]
    i = np.argmax((np.diff(I) > 0) & (r[1:] > 0.5 * pr["airy_r0"]))   # first minimum
    assert r[i] == pytest.approx(pr["airy_r0"], rel=2e-3)


@pytest.mark.parametrize("dz", [0.15e-3, -0.15e-3, 0.0])
def test_probe_matches_traced_electrons_where_rays_dominate(tab, dz):
    """Wave probe (pupil phase from rays + Debye propagation) vs an independent 3D ensemble trace."""
    from temray.wavefront import probe
    from temray.column import Column
    rho = 100e-6 if dz else 200e-6
    w = wavefront(tab, "L", 2000, 200, "parallel", rho, tab.z_lines[0])
    pr = probe(w, w["z_ref"] + dz, budget=2e8)
    assert pr["ok"]
    rays = make_beam(20000, profile="disc", size=rho, z=tab.z_lines[0], seed=5)
    col = Column([tab], z_source=tab.z_lines[0], z_end=w["z_ref"] + dz + 1e-4, tube_radius=tab.r_track)
    col.add_monitor("d", w["z_ref"] + dz); col.set_excitation({"L": 2000})
    x, y, *_, ok = col.trace(rays).at("d")
    assert pr["r50_wave"] == pytest.approx(np.median(np.hypot(x[ok], y[ok])), rel=0.03)


def test_probe_refuses_unresolvable_beam(tab):
    from temray.wavefront import probe
    w = wavefront(tab, "L", 2000, 200, "parallel", 3e-3, tab.z_lines[0])
    pr = probe(w, w["z_ref"])
    assert not pr["ok"] and 100e-6 < pr["rho_fit"] < 1e-3          # suggests a smaller beam that fits


def test_thin_beam_aberration_matches_wide_beam():
    """Regression: with elements much larger than the beam next to the axis, the FE field's
    r^2 structure is unresolved and thin beams got a wrong Cs (385 instead of 422 mm at
    refine 2).  The default axis-strip refinement (mesh_settings) must make the third-order
    Cs from a 100 um beam equal to the one from a 2 mm beam."""
    from temray.lens import LensParams
    p = LensParams.load(os.path.join(os.path.dirname(__file__), "..", "params", "ppt_lens_80mm.json"))
    p.z_c = 0.0
    t = solve_lens(p, refine=1.5, cache_dir=None, verbose=False)
    za = t.z_lines[0]
    thin = wavefront(t, p.name, 2000, 200, "parallel", 100e-6, za)["Cs"]
    wide = wavefront(t, p.name, 2000, 200, "parallel", 2e-3, za)["Cs"]
    assert thin == pytest.approx(wide, rel=0.02)

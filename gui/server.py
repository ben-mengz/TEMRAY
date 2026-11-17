"""Interactive lens designer: drag the geometry in the browser, get field + rays.

    .venv/bin/python gui/server.py            # then open http://127.0.0.1:8765

Backend for gui/index.html.  Endpoints (JSON, lengths in mm in and out):
  GET  /api/default            default parameter set (params/ppt_lens_80mm.json)
  GET  /api/schema             every function input with unit and meaning (temray.lens_model.PARAMS)
  POST /api/simulate           {params, beam, refine} -> geometry, flux lines,
                               axis field, optics numbers and traced rays
  POST /api/probe              {id, r_mm, z_mm, NI} -> FE B_r, B_z, |B| at that point

The FE solve uses temray.fem.solve_lens (same model as run_lens.py); the rays
are traced with the full 3D tracer (temray.column.Column).  Solves are kept in
a small in-memory cache, so changing only the electron parameters re-traces
without re-solving.
"""
import argparse
import collections
import json
import math
import os
import sys
import threading
import time
import traceback
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from temray.lens import LensParams                     # noqa: E402
from temray.fem import solve_lens                      # noqa: E402
from temray.column import Column                       # noqa: E402
from temray.paraxial import transfer                   # noqa: E402
from temray.constants import kinematics, MU0           # noqa: E402
from temray.source import make_beam                    # noqa: E402
from temray.wavefront import wavefront                 # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(ROOT, "params", "ppt_lens_80mm.json")
_lock = threading.Lock()                               # NGSolve / numba: one job at a time
_cache = collections.OrderedDict()                     # (key, refine) -> solve result
_CACHE_N = 12


def flux_lines(grid, density=1.0):
    """Field lines = contours of psi = r A_phi.

    Levels at psi_max (k/N)^2: near the axis psi ~ B r^2 / 2, so square-law levels
    give lines evenly spaced in r there (the axis field is not lost against the
    much larger flux in the iron); N = 40 * density (both signs of psi)."""
    import contourpy
    rg, zg, psi = grid
    gen = contourpy.contour_generator(rg, zg, psi)
    pmax = np.abs(psi).max()
    N = int(np.clip(round(40 * density), 4, 400))
    levels = pmax * (np.arange(1, N + 1) / N) ** 2
    out = []
    for lv in np.concatenate([levels, -levels]):
        if not (psi.min() <= lv <= psi.max()):
            continue
        for seg in gen.lines(lv):
            if len(seg) > 2:
                out.append(np.round(seg[:: max(1, len(seg) // 400)], 4).tolist())
    return out


def _solve(p, refine):
    """FE solve + flux lines, cached by geometry key."""
    k = (p.key(), float(refine))
    if k in _cache:
        _cache.move_to_end(k)
        return _cache[k], True
    t0 = time.perf_counter()
    tab, fe = solve_lens(p, refine=refine, cache_dir=None, verbose=False, return_fe=True)
    mesh, gfu, Br, Bz = fe[0]
    t_solve = time.perf_counter() - t0
    # flux function psi = r * A_phi = r^2 u; its contours are the field lines
    r_max = p.r_out + p.margin_r
    z0, z1 = p.z_range[0] - p.z_c, p.z_range[1] - p.z_c

    def psi_grid(r1, za_, zb_, nr):
        nz = max(nr // 2, int(nr * (zb_ - za_) / r1))
        rg = np.linspace(0, r1, nr) * 0.9999
        zg = np.linspace(za_, zb_, nz) * 0.9999
        R, Z = np.meshgrid(rg, zg)
        u = gfu(mesh(R.ravel(), Z.ravel())).reshape(R.shape)
        return rg * 1e3, zg * 1e3, R ** 2 * u
    rz = max(max(p.up.r_face, p.dn.r_face) * 1.6, 4 * p.r_min)
    zoom_box = (rz, -max(3 * p.up.gap, 0.6 * rz), max(3 * p.dn.gap, 0.6 * rz))
    # flux function on a fine grid of the whole box and a finer one of the gap region;
    # the contour lines are drawn per request (density can change without a re-solve)
    grids = dict(full=psi_grid(r_max, z0, z1, 360), zoom=psi_grid(*zoom_box, 300))
    lines = flux_lines(grids["full"], 1.0)
    # |B| per ampere-turn as colour images (the page scales by NI): whole solve
    # box, and a finer one of the pole-piece region (same box as the page's zoom)
    import io, base64
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # peak on-axis |B| per ampere-turn: the alternative colour-scale maximum, so that
    # the (weaker) field on the axis is not lost against the pole-tip corners
    zax = np.linspace(z0, z1, 2001) * 0.9999
    b_axis = float(np.abs(Bz(mesh(np.zeros_like(zax), zax))).max())

    def png(B, bmax):
        buf = io.BytesIO()
        plt.imsave(buf, np.clip(B / bmax, 0, 1), cmap="inferno", vmin=0, vmax=1, origin="upper", format="png")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    def bimage(r1, za_, zb_, n=320, bmax=None):
        nz_ = max(n // 2, int(n * (zb_ - za_) / r1))
        rc = (np.arange(n) + 0.5) / n * r1
        zc = za_ + (np.arange(nz_) + 0.5) / nz_ * (zb_ - za_)
        R2, Z2 = np.meshgrid(rc, zc)
        pts = mesh(R2.ravel(), Z2.ravel())
        B = np.hypot(Br(pts).ravel(), Bz(pts).ravel()).reshape(R2.shape)
        bmax = float(np.percentile(B, 99.5)) if bmax is None else bmax
        return dict(png=png(B, bmax), png_axis=png(B, b_axis),
                    extent_mm=[0, r1 * 1e3, za_ * 1e3, zb_ * 1e3], bmax_per_At=bmax, baxis_per_At=b_axis)
    field = bimage(r_max, z0, z1)
    field_zoom = bimage(*zoom_box, n=300, bmax=field["bmax_per_At"])
    # the FE mesh: vertices (mm) and triangles
    import ngsolve as ngs
    V = np.array([v.point for v in mesh.vertices]) * 1e3
    T = np.array([[v.nr for v in e.vertices] for e in mesh.Elements(ngs.VOL)], int)
    mesh_out = dict(v=np.round(V, 3).tolist(), t=T.tolist())
    res = dict(id=str(abs(hash(k))), fe=(mesh, Br, Bz), r_max=r_max, zlim=(z0, z1), tab=tab, lines=lines, grids=grids, field=field, field_zoom=field_zoom, mesh=mesh_out, t_solve=t_solve, info=tab.info)
    _cache[k] = res
    while len(_cache) > _CACHE_N:
        _cache.popitem(last=False)
    return res, False


def _rays(beam, p, z_start, kq, e=None):
    """Initial rays in the x-z plane (meridional).  Lengths in m, angles in rad.

    With an ensemble definition `e` the fan spans that ensemble (one beam
    definition for all views): point source -> fan of angles over +-alpha,
    otherwise fan of positions over +-size (2 sigma for a Gaussian); tilt added."""
    n = int(np.clip(beam.get("n_rays", 15), 1, 101))
    s = np.linspace(-1, 1, n) if n > 1 else np.zeros(1)
    if e is not None:
        tilt, tilt_y = float(e.get("tilt_mrad", 0)) * 1e-3, float(e.get("tilt_y_mrad", 0)) * 1e-3
        x0, y0 = float(e.get("x0_um", 0)) * 1e-6, float(e.get("y0_um", 0)) * 1e-6
        size = float(e.get("size_um", 1000)) * 1e-6 * (2 if e.get("profile") == "gaussian" else 1)
        if e.get("profile") == "point":
            alpha = 0.0 if e.get("angular", "parallel") == "parallel" else float(e.get("alpha_mrad", 1)) * 1e-3
            alpha *= 2 if e.get("angular") == "gaussian" else 1
            x, a = np.full(n, x0), s * alpha + tilt
        else:
            x, a = x0 + s * size, np.full(n, tilt)
        sx, sy = np.tan(a), np.full(n, tilt_y)
        nz = 1 / np.sqrt(1 + sx ** 2 + sy ** 2)
        return dict(x=x, y=np.full(n, y0), z=np.full(n, z_start), nx=sx * nz, ny=sy * nz,
                    nz=nz, kq=np.full(n, kq))
    if beam.get("type", "parallel") == "parallel":
        x = s * beam.get("radius_frac", 0.5) * p.rt
        a = np.zeros(n)
    else:                                        # point source on axis
        x = np.zeros(n)
        a = s * beam.get("alpha_mrad", 2.0) * 1e-3
    return dict(x=x, y=np.zeros(n), z=np.full(n, z_start), nx=np.sin(a), ny=np.zeros(n),
                nz=np.cos(a), kq=np.full(n, kq))


def _stats(x, y, sx, sy, ok):
    """Centroid, rms radius about it, 99% radius, rms slope (all on the valid rays)."""
    if not ok.any():
        return dict(n=0)
    x, y, sx, sy = x[ok], y[ok], sx[ok], sy[ok]
    cx, cy = x.mean(), y.mean()
    r = np.hypot(x - cx, y - cy)
    return dict(n=int(ok.sum()), cx_um=cx * 1e6, cy_um=cy * 1e6, r_rms_um=float(np.sqrt((r * r).mean()) * 1e6),
                r99_um=float(np.percentile(r, 99) * 1e6),
                a_rms_mrad=float(np.sqrt(((sx - sx.mean()) ** 2 + (sy - sy.mean()) ** 2).mean()) * 1e3))


def ensemble(e, tab, name, NI, kV, za, zb, z_img):
    """Trace an electron ensemble from an input plane to an output plane.

    e: n, profile (disc|gaussian|point), size_um, angular (parallel|cone|gaussian),
       alpha_mrad, dE_eV, tilt_mrad, seed, z_in_mm (None = start of the field region),
       out (focus|image|end|custom), z_out_mm.  z in mm from the gap centre."""
    n = int(np.clip(e.get("n", 1000), 1, 20000))
    z_in = za if e.get("z_in_mm") is None else float(e["z_in_mm"]) * 1e-3
    kq = kinematics(kV * 1e3)["kq"]
    mode = e.get("out", "focus")
    note = ""
    if mode == "custom":
        z_out = float(e.get("z_out_mm", 0)) * 1e-3
    elif mode == "end":
        z_out = zb
    elif mode == "image":                     # Gaussian image of the input plane
        col = Column([tab], z_source=min(z_in, za) - 1e-3, z_end=zb + 1e-3, tube_radius=tab.r_track)
        col.set_excitation({name: NI})
        M, _ = transfer(col, z_in, zb, kq)
        d = -M[0, 1] / M[1, 1] if M[1, 1] != 0 else -1
        if d > 0:
            z_out = zb + d
        else:
            z_out, note = zb, "no real image of the input plane behind the field region; showing the field end"
    else:                                     # paraxial focus of a parallel beam
        if np.isfinite(z_img) and z_img > z_in:
            z_out = z_img
        else:
            z_out, note = zb, "paraxial focus not downstream of the input plane; showing the field end"
    if not z_out > z_in + 1e-6:
        raise ValueError("output plane must lie downstream of the input plane")
    rays = make_beam(n, T_eV=kV * 1e3, profile=e.get("profile", "disc"), size=float(e.get("size_um", 1000)) * 1e-6,
                     angular=e.get("angular", "parallel"), alpha=float(e.get("alpha_mrad", 1)) * 1e-3,
                     dE_rms=float(e.get("dE_eV", 0)), tilt_x=float(e.get("tilt_mrad", 0)) * 1e-3,
                     tilt_y=float(e.get("tilt_y_mrad", 0)) * 1e-3, x0=float(e.get("x0_um", 0)) * 1e-6,
                     y0=float(e.get("y0_um", 0)) * 1e-6, seed=int(e.get("seed", 0)), z=z_in)
    col = Column([tab], z_source=z_in, z_end=z_out + 1e-4, tube_radius=tab.r_track)
    col.add_monitor("out", z_out)
    col.set_excitation({name: NI})
    t0 = time.perf_counter()
    res = col.trace(rays)
    t = time.perf_counter() - t0
    x, y, nx, ny, nz, _, ok = res.at("out")
    # 3D paths of a subset (for the 3D view): same electrons, sampled on ~120 planes up to the detector
    npath = int(np.clip(e.get("n_paths", 200), 0, min(n, 1000)))
    paths = []
    if npath:
        zs = np.linspace(z_in, z_out, 122)[1:-1]
        pc = Column([tab], z_source=z_in, z_end=z_out + 1e-4, tube_radius=tab.r_track)
        for i, zz in enumerate(zs):
            pc.add_monitor(f"p{i}", zz)
        pc.add_monitor("det", z_out)
        pc.set_excitation({name: NI})
        sub = {k: v[:npath] for k, v in rays.items()}
        pr = pc.trace(sub)
        X = [sub["x"]] + [pr.at(f"p{i}")[0] for i in range(len(zs))] + [pr.at("det")[0]]
        Y = [sub["y"]] + [pr.at(f"p{i}")[1] for i in range(len(zs))] + [pr.at("det")[1]]
        X, Y = np.array(X) * 1e3, np.array(Y) * 1e3                     # mm, shape (planes, electrons)
        zp = np.concatenate([[z_in], zs, [z_out]]) * 1e3
        paths = dict(z_mm=np.round(zp, 4).tolist(),
                     x_mm=np.where(np.isfinite(X), np.round(X, 5), np.nan).T.tolist(),
                     y_mm=np.where(np.isfinite(Y), np.round(Y, 5), np.nan).T.tolist())
    sx_in, sy_in = rays["nx"] / rays["nz"], rays["ny"] / rays["nz"]
    with np.errstate(invalid="ignore", divide="ignore"):
        sx, sy = nx / nz, ny / nz
    all_in = np.ones(n, bool)
    lost = int(n - ok.sum())
    q = lambda a, s: np.where(np.isfinite(a), np.round(a * s, 4), np.nan)
    pin = np.stack([q(rays["x"], 1e6), q(rays["y"], 1e6), q(sx_in, 1e3), q(sy_in, 1e3)], 1)
    pout = np.stack([q(x, 1e6), q(y, 1e6), q(sx, 1e3), q(sy, 1e3)], 1)
    return dict(n=n, lost=lost, transmission=float(ok.mean()), z_in_mm=z_in * 1e3, z_out_mm=z_out * 1e3,
                note=note, t_trace=t, dE_rms_eV=float((rays["T"] - kV * 1e3).std()),
                stats_in=_stats(rays["x"], rays["y"], sx_in, sy_in, all_in), stats_out=_stats(x, y, sx, sy, ok),
                p_in=pin.tolist(), p_out=pout.tolist(), paths=paths)


def phase(e, tab, name, NI, kV, za, z_det=None, col=None):
    """Wavefront phase maps for the ensemble's beam, when it is coherent and axisymmetric."""
    if not e:
        return None
    prof, ang = e.get("profile", "disc"), e.get("angular", "parallel")
    if any(abs(float(e.get(k, 0))) > 0 for k in ("tilt_mrad", "tilt_y_mrad", "x0_um", "y0_um")):
        return dict(ok=False, why="beam tilt or centre offset breaks the axial symmetry: phase map only for a centred, untilted beam")
    if prof != "point" and ang == "parallel":
        kind = "parallel"
        rho_max = float(e.get("size_um", 1000)) * 1e-6 * (3 if prof == "gaussian" else 1)
        rho_max = min(rho_max, 0.98 * tab.r_track)
    elif prof == "point" and ang != "parallel":
        kind = "point"
        rho_max = float(e.get("alpha_mrad", 1)) * 1e-3 * (3 if ang == "gaussian" else 1)
    else:
        return dict(ok=False, why="a single wavefront exists only for a parallel beam (plane wave) or an "
                                  "on-axis point source (spherical wave); this beam has independent spreads "
                                  "in position and angle (incoherent)")
    z_in = za if e.get("z_in_mm") is None else float(e["z_in_mm"]) * 1e-3
    try:
        w = wavefront(tab, name, NI, kV, kind, rho_max, z_in, n_fan=801)
    except ValueError as err:
        return dict(ok=False, why=str(err))
    tw = 2 * math.pi
    idx = np.unique(np.linspace(0, len(w["rho"]) - 1, 400).astype(int))
    r6 = lambda a, s=1.0: np.round(np.asarray(a)[idx] * s, 6).tolist()
    return dict(ok=True, kind=kind, gaussian=(prof == "gaussian" or ang == "gaussian"),
                lam_pm=w["lam"] * 1e12, z_pin_mm=w["z_pin"] * 1e3, z_ref_mm=w["z_ref"] * 1e3, z_in_mm=z_in * 1e3,
                rho=r6(w["rho"], 1e6 if kind == "parallel" else 1e3),           # um (parallel) or mrad (point)
                u_in_um=r6(w["u_in"], 1e6), phi_in_waves=r6(w["phi_in"], 1 / tw),
                a_ref_mrad=r6(w["a_ref"], 1e3), eps_um=r6(w["eps"], 1e6),
                W_waves=r6(w["W"], 1 / tw), W_fit_waves=r6(w["W_fit"], 1 / tw),
                Cs_mm=w["Cs"] * 1e3, defocus_um=w["defocus"] * 1e6, W_pv_waves=w["W_pv_waves"],
                W_rms_waves=w["W_rms_waves"], fit_resid_waves=w["fit_resid_waves"],
                n_rays=w["n_rays"], clipped=w["clipped"])


# Public deployments (TEMRAY_PUBLIC=1, set in the Dockerfile) cap the work one request
# can ask for, so a single visitor cannot keep the instance busy for minutes.
PUBLIC = os.environ.get("TEMRAY_PUBLIC") == "1"
LIMITS = dict(refine=3.0, n=5000, n_paths=300, n_rays=41) if PUBLIC else dict(refine=4.0, n=20000, n_paths=1000, n_rays=101)


def _limit(req):
    req = dict(req)
    req["refine"] = min(float(req.get("refine", 1.5)), LIMITS["refine"])
    b = dict(req.get("beam") or {})
    b["n_rays"] = min(int(b.get("n_rays", 15)), LIMITS["n_rays"])
    req["beam"] = b
    if req.get("ensemble"):
        e = dict(req["ensemble"])
        e["n"] = min(int(e.get("n", 1000)), LIMITS["n"])
        e["n_paths"] = min(int(e.get("n_paths", 0) or 0), LIMITS["n_paths"])
        req["ensemble"] = e
    return req


def simulate(req):
    p = LensParams.from_dict(dict(req["params"], unit="mm"))
    p.name = "LENS"
    p.z_c = 0.0
    beam = req.get("beam", {})
    refine = float(np.clip(req.get("refine", 1.5), 0.5, 4))
    kV = float(beam.get("kV", 200.0))
    NI = float(beam.get("NI", 2000.0))
    kq = kinematics(kV * 1e3)["kq"]
    polys = p.polygons()                       # raises ValueError for invalid parameters
    S, cached = _solve(p, refine)
    dens = float(np.clip(req.get("flux_density", 1.0), 0.1, 10))
    tab = S["tab"]
    za, zb = tab.z_lines[0], tab.z_lines[-1]

    # paraxial optics of the lens alone
    col = Column([tab], z_source=za - 1e-3, z_end=zb + 1e-3, tube_radius=tab.r_track)
    col.set_excitation({p.name: NI})
    M, th = transfer(col, za, zb, kq)
    f = -1.0 / M[1, 0] if M[1, 0] != 0 else math.inf
    z_img = zb - M[0, 0] / M[1, 0] if M[1, 0] != 0 else math.inf
    z = np.linspace(za, zb, 1500)
    bz = col.axis_B(z)
    ampere = float(np.trapezoid(bz, z) / (MU0 * NI)) if NI else float("nan")

    # electron ensemble (also defines the trajectory fan below)
    e = req.get("ensemble")
    ens = ensemble(e, tab, p.name, NI, kV, za, zb, z_img) if e else None
    # 3D trace: from the source plane down to below the focus (or a fixed drift)
    if e:
        z_start = ens["z_in_mm"] * 1e-3
    elif beam.get("type", "parallel") == "parallel":
        z_start = za
    else:
        z_start = za - float(beam.get("z_obj_mm", 20.0)) * 1e-3
    drift = float(beam.get("drift_mm", 0)) * 1e-3
    if drift <= 0:
        drift = (np.clip(z_img - zb, 0, 0.3) + 0.3 * abs(f)) if np.isfinite(z_img) else 0.05
        drift = float(np.clip(drift, 5e-3, 0.4))
    z_end = zb + drift
    if ens:                                       # show the fan down to the detector
        z_end = max(z_end, ens["z_out_mm"] * 1e-3 + 2e-3)
    tc = Column([tab], z_source=z_start, z_end=z_end, tube_radius=tab.r_track)
    zm = np.linspace(z_start, z_end, 401)[1:-1]
    for i, zz in enumerate(zm):
        tc.add_monitor(f"m{i}", zz)
    tc.set_excitation({p.name: NI})
    rays = _rays(beam, p, z_start, kq, e)
    t0 = time.perf_counter()
    out = tc.trace(rays, tol_x=1e-10)
    t_trace = time.perf_counter() - t0
    # Larmor angle theta(z) from the axis field: u = Re[(x + i y) exp(-i theta)]
    zt = np.concatenate([[z_start], zm, [z_end]])
    bt = tc.axis_B(np.linspace(z_start, z_end, 4001))
    zt_f = np.linspace(z_start, z_end, 4001)
    theta_f = np.concatenate([[0], np.cumsum(-0.5 * kq * 0.5 * (bt[1:] + bt[:-1]) * np.diff(zt_f))])
    theta = np.interp(zt, zt_f, theta_f)
    W = np.full((len(zt), rays["x"].size), np.nan, complex)
    W[0] = rays["x"] + 1j * rays["y"]
    for i in range(len(zm)):
        x, y, *_, ok = out.at(f"m{i}")
        W[i + 1] = np.where(ok, x + 1j * y, np.nan)
    xe, ye, *_, oke = out.at("end")
    W[-1] = np.where(oke, xe + 1j * ye, np.nan)
    U = W * np.exp(-1j * theta)[:, None]
    u, v = U.real, U.imag                       # in / out of the Larmor meridional plane
    # axis crossings (beyond the start) per ray
    cross = []
    for j in range(u.shape[1]):
        uj = u[:, j]
        for i in range(2, len(zt)):
            a, b = uj[i - 1], uj[i]
            if np.isfinite(a) and np.isfinite(b) and a * b < 0:
                cross.append([(zt[i - 1] + (zt[i] - zt[i - 1]) * a / (a - b)) * 1e3, j])
                break
    outc = out.outcomes()
    nan2none = lambda A: [[None if not np.isfinite(x) else round(float(x) * 1e6, 4) for x in col_] for col_ in A.T]
    return dict(
        ok=True, cached=cached, solve_id=S["id"], ensemble=ens,
        phase=phase(e, tab, p.name, NI, kV, za, z_det=ens["z_out_mm"] * 1e-3 if ens else None, col=col),
        polygons=dict(iron=[(P * 1e3).round(4).tolist() for P in polys["iron"]],
                      coil=[(P * 1e3).round(4).tolist() for P in polys["coil"].values()]),
        flux_lines=flux_lines(S["grids"]["full"], dens), flux_lines_zoom=flux_lines(S["grids"]["zoom"], dens),
        field=S["field"], field_zoom=S["field_zoom"], mesh=S["mesh"],
        axis=dict(z=(z * 1e3).round(4).tolist(), Bz=bz.round(6).tolist()),
        rays=dict(z=(zt * 1e3).round(4).tolist(), u_um=nan2none(u), v_um=nan2none(v), crossings=cross),
        summary=dict(peak_B=float(np.abs(bz).max()), z_peak=float(z[np.abs(bz).argmax()] * 1e3),
                     focal_length_mm=f * 1e3, image_focus_mm=z_img * 1e3,
                     larmor_deg=float(np.degrees(th)), ampere_check=ampere,
                     iron_B_max=float(S["info"]["bmax_iron_per_At"][0] * NI),
                     iron_B_99=float(S["info"]["bq99_iron_per_At"][0] * NI),
                     transmitted=float(outc.get("transmitted", 0)),
                     elements=int(S["info"]["nel"]), t_solve=S["t_solve"], t_trace=t_trace,
                     kq=kq, r_track_mm=tab.r_track * 1e3, z_range_mm=[za * 1e3, zb * 1e3],
                     z_trace_mm=[z_start * 1e3, z_end * 1e3]),
    )


def probe(req):
    """FE field at one point (lengths mm, field T at excitation NI) of a cached solve."""
    S = next((v for v in _cache.values() if v["id"] == req["id"]), None)
    if S is None:
        return {"ok": False, "error": "solve no longer cached; move a handle to re-solve"}
    r, z = float(req["r_mm"]) * 1e-3, float(req["z_mm"]) * 1e-3
    if not (0 <= r <= S["r_max"] and S["zlim"][0] <= z <= S["zlim"][1]):
        return {"ok": False, "error": "outside the solve box"}
    mesh, Br, Bz = S["fe"]
    pt = mesh(max(r, 1e-9), z)
    NI = float(req.get("NI", 1.0))
    br, bz = float(Br(pt)) * NI, float(Bz(pt)) * NI
    return {"ok": True, "Br": br, "Bz": bz, "B": math.hypot(br, bz)}


class H(BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):
        sys.stderr.write("[gui] " + fmt % a + "\n")

    def _send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body, allow_nan=False, default=float).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, open(os.path.join(HERE, "index.html"), "rb").read(), "text/html; charset=utf-8")
        elif self.path == "/view3d.js":
            self._send(200, open(os.path.join(HERE, "view3d.js"), "rb").read(), "text/javascript; charset=utf-8")
        elif self.path == "/api/schema":
            from temray.lens_model import params_doc
            self._send(200, params_doc())
        elif self.path == "/api/default":
            d = json.load(open(DEFAULT))
            d.pop("unit", None)
            self._send(200, d)
        else:
            self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        if self.path not in ("/api/simulate", "/api/probe"):
            return self._send(404, {"ok": False, "error": "not found"})
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            with _lock:
                res = simulate(_limit(req)) if self.path == "/api/simulate" else probe(req)
            self._send(200, _finite(res))
        except ValueError as e:
            self._send(200, {"ok": False, "error": str(e)})
        except Exception as e:                      # keep the server alive, report to the page
            traceback.print_exc()
            self._send(200, {"ok": False, "error": f"{type(e).__name__}: {e}"})


def _finite(o):
    """JSON has no inf/nan: map them to None."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    return o


def main():
    ap = argparse.ArgumentParser()
    # Cloud Run (and most container hosts) pass the port in $PORT and need 0.0.0.0
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8765)))
    ap.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"))
    ap.add_argument("--open", action="store_true", help="open the page in the default browser when ready")
    a = ap.parse_args()
    print("[gui] warming up (FE solve + numba compile) ...", flush=True)
    d = json.load(open(DEFAULT))
    d.pop("unit", None)
    t0 = time.perf_counter()
    simulate(dict(params=d, beam=dict(n_rays=3)))
    try:
        srv = ThreadingHTTPServer((a.host, a.port), H)
    except OSError as err:
        print(f"[gui] cannot listen on {a.host}:{a.port} ({err}). Is it already running? "
              f"Open http://{a.host}:{a.port} or start with --port <other>.", flush=True)
        sys.exit(1)
    url = f"http://{a.host}:{a.port}"
    print(f"[gui] ready in {time.perf_counter() - t0:.1f} s: {url}   (Ctrl+C to stop)", flush=True)
    if a.open:
        import webbrowser
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("[gui] stopped", flush=True)


if __name__ == "__main__":
    main()

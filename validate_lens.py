"""Checks of the parametrised lens model (temray/lens.py + temray/fem.py).

    python validate_lens.py            # ~1-2 min, writes results/lens_validation.{log,json}

1. Rectangular special case = tem200's OBJ lens: new unstructured solver vs the
   structured solver of fields.py (cached table), axis field and focal length,
   plus refinement of the new solver.
2. Spline table vs the FE field itself, anywhere in the bore.
3. Mirror symmetry: a symmetric parameter set must give a symmetric field.
4. The slide (pptx) lens: mesh convergence of the axis field and focal length.
5. Full 3D tracer through the slide lens vs the paraxial model.
"""
import json, os, sys, time
import numpy as np

from temray import tem200
from temray.lens import LensParams, Pole, ppt_lens
from temray.fem import solve_lens
from temray.column import Column
from temray.paraxial import transfer
from temray.constants import kinematics, MU0

os.makedirs("results", exist_ok=True)
log = open("results/lens_validation.log", "w")
R = {}


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s); log.write(s + "\n"); log.flush()


def head(s):
    say("\n" + "=" * 78 + "\n" + s + "\n" + "=" * 78)


kq = kinematics(200e3)["kq"]


def optics(tab, NI):
    """Thick-lens focal length and axis field for excitation NI."""
    col = Column([tab], z_source=tab.z_lines[0] - 1e-3, z_end=tab.z_lines[-1] + 1e-3,
                 tube_radius=tab.r_track)
    col.set_excitation({tab.coil_names[0]: NI})
    M, th = transfer(col, tab.z_lines[0], tab.z_lines[-1], kq)
    return -1.0 / M[1, 0], col


def axis(tab, NI, z):
    return tab.axis_field(tab.coef({tab.coil_names[0]: NI}, "smooth" if tab.smooth_unit is not None else "fe"), z)


# ---------------------------------------------------------------------------
head("1. Rectangular special case: tem200 OBJ rebuilt from the template")
obj = LensParams(name="OBJ", z_c=tem200.Z_OBJ, r_bore=3e-3, r_out=80e-3, t_shell=14e-3,
                 h_up=60e-3, h_dn=60e-3, t_plate_up=15e-3, t_plate_dn=15e-3,
                 up=Pole(3e-3, 26e-3, [(26e-3, 45e-3)]), dn=Pole(3e-3, 26e-3, [(26e-3, 45e-3)]),
                 coil_r0=32e-3, coil_r1=62e-3, coil_d_up=43e-3, coil_d_dn=43e-3,
                 r_track=3e-3, margin_z=15e-3, margin_r=25e-3)
ref = [t for t in tem200.get_tables(2.0, 4) if t.name == "OBJ"][0]
NI = 3801.179
z = np.linspace(ref.z_lines[0], ref.z_lines[-1], 6001)
b_ref = axis(ref, NI, z)
f_ref, _ = optics(ref, NI)
say(f"  structured solver (fields.py, refine 2): peak B {b_ref.max():.5f} T, f = {f_ref*1e3:.5f} mm")
R["rect"] = []
for rf in (2, 4, 8):
    t0 = time.perf_counter()
    tab = solve_lens(obj, refine=rf, verbose=False)
    b = axis(tab, NI, z)
    f, _ = optics(tab, NI)
    d = np.abs(b - b_ref).max() / b_ref.max()
    amp = np.trapezoid(axis(tab, 1.0, z), z) / MU0
    say(f"  unstructured refine {rf}: {tab.info['nel']:7d} el  peak B {b.max():.5f} T  "
        f"max|dB|/B0 vs structured {d:.2e}  f = {f*1e3:.5f} mm (rel {f/f_ref-1:+.2e})  "
        f"Ampere {amp:.4f}  [{time.perf_counter()-t0:.1f} s]")
    R["rect"].append(dict(refine=rf, nel=tab.info["nel"], dB=d, f=f, df=f / f_ref - 1, ampere=amp))

# ---------------------------------------------------------------------------
head("2. Spline table vs the FE field in the bore (slide lens, 80 mm outer radius)")
p = ppt_lens(80e-3, name="PPT", z_c=0.5)
tab, fe = solve_lens(p, refine=2, return_fe=True, verbose=False)
mesh, gfu, Br, Bz = fe[0]
rng = np.random.default_rng(0)
n = 20000
r = p.rt * np.sqrt(rng.random(n)) * 0.999
zr = rng.uniform(p.z_c - 2 * p.r_bore, p.z_c + 2 * p.r_bore, n)      # around the gap
za = rng.uniform(*p.z_range, n)
B0 = abs(axis(tab, 1.0, np.linspace(*p.z_range, 4001))).max()
for lab, zz in (("gap region", zr), ("whole table", za)):
    pts = mesh(r, zz - p.z_c)
    br_fe, bz_fe = Br(pts).ravel(), Bz(pts).ravel()
    br_t, bz_t = tab.eval_smooth(tab.coef({"PPT": 1.0}, "smooth"), r, zz)
    err = np.maximum(np.abs(br_t - br_fe), np.abs(bz_t - bz_fe)) / B0
    for frac in (0.25, 0.5, 0.8, 1.0):
        m = r < frac * p.r_bore
        say(f"  {lab:12s} r < {frac:4.2f} r_bore: max |B_table - B_FE| / B_peak = {err[m].max():.2e}")
        R[f"table_vs_fe_{lab}_r<{frac}"] = float(err[m].max())
say("  (the error at r -> r_bore comes from the pole-face corners, where the linear-iron field is singular)")

# ---------------------------------------------------------------------------
head("3. Mirror symmetry of a symmetric parameter set")
sym = ppt_lens(80e-3, name="SYM", z_c=0.5)
sym.dn = Pole(sym.up.gap, sym.up.r_face, list(sym.up.flank))
sym.h_dn, sym.t_plate_dn = sym.h_up, sym.t_plate_up
ts = solve_lens(sym, refine=2, verbose=False)
dz = np.linspace(0, sym.h_up + sym.margin_z - 1e-6, 2001)
b1, b2 = axis(ts, 1.0, sym.z_c - dz), axis(ts, 1.0, sym.z_c + dz)
e = np.abs(b1 - b2).max() / b1.max()
say(f"  max |B(z_c - d) - B(z_c + d)| / B_peak = {e:.2e}  (unstructured mesh is not mirror-symmetric;"
    f" this is the mesh noise level)")
ta = solve_lens(p, refine=2, verbose=False)
b1, b2 = axis(ta, 1.0, p.z_c - dz[dz < p.h_up]), axis(ta, 1.0, p.z_c + dz[dz < p.h_up])
say(f"  slide lens as drawn (asymmetric poles): same measure = {np.abs(b1-b2).max()/b1.max():.2e}")
R["mirror_sym"] = e

# ---------------------------------------------------------------------------
head("4. Slide lens: mesh convergence (NI = 2000 A-t)")
NI = 2000.0
zz = np.linspace(*p.z_range, 6001)
res = []
for rf in (1, 2, 3, 4, 6):
    t0 = time.perf_counter()
    t = solve_lens(p, refine=rf, verbose=False)
    res.append((rf, t, axis(t, NI, zz), optics(t, NI)[0], time.perf_counter() - t0))
bF, fF = res[-1][2], res[-1][3]
R["ppt_conv"] = []
for rf, t, b, f, sec in res:
    say(f"  refine {rf}: {t.info['nel']:7d} el, {t.info['nknots']:4d} z-knots  peak B {b.max():.5f} T  "
        f"f = {f*1e3:.5f} mm   vs refine 6: max|dB|/B0 {np.abs(b-bF).max()/bF.max():.2e}, "
        f"df/f {f/fF-1:+.2e}   [{sec:.1f} s]   iron |B| 99%/max {t.info['bq99_iron_per_At'][0]*NI:.2f}/"
        f"{t.info['bmax_iron_per_At'][0]*NI:.2f} T")
    R["ppt_conv"].append(dict(refine=rf, nel=t.info["nel"], f=f, peak=float(b.max())))

# ---------------------------------------------------------------------------
head("5. Full 3D tracer through the slide lens vs the paraxial model")
tab = solve_lens(p, refine=2, verbose=False)
col = Column([tab], z_source=p.z_range[0] - 0.05, z_end=p.z_range[1] + 0.05, tube_radius=5e-3)
col.add_monitor("exit", p.z_range[1] + 0.05 - 1e-9)
col.set_excitation({"PPT": NI})
x0, a0 = 1e-6, 0.0
M, th = transfer(col, col.z_source, col.z_end, kq)
rays = dict(x=np.array([x0]), y=np.zeros(1), z=np.array([col.z_source]), nx=np.zeros(1), ny=np.zeros(1),
            nz=np.ones(1), kq=np.array([kq]))
out = col.trace(rays, tol_x=1e-12)
w3 = out.x[0] + 1j * out.y[0]
wp = M[0, 0] * x0 * np.exp(1j * th)           # Larmor-frame solution rotated back
say(f"  paraxial  x+iy = {wp:.6e} m\n  3D tracer x+iy = {w3:.6e} m\n  |w3 - wp| / |wp| = {abs(w3 - wp) / abs(wp):.1e}"
    f"   (rotation {np.degrees(th):.3f} deg, M00 = {M[0, 0]:+.4f})")
R["tracer_vs_paraxial"] = abs(w3 - wp) / abs(wp)

json.dump(R, open("results/lens_validation.json", "w"), indent=1, default=float)
say("\nwritten results/lens_validation.log, results/lens_validation.json")

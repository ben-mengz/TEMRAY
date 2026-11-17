"""Longitudinal-aberration coefficient C (z_cross = z_par - C rho^2 - ...) for FIXED beam radii, per lens."""
import sys, json, time
import numpy as np
sys.path.insert(0, ".")
from temray import tem200
from temray.column import Column
from temray.constants import kinematics
EX = json.load(open("results/summary.json"))["excitations"]
kq = kinematics(200e3)["kq"]
RHO = (16e-6, 31e-6, 62e-6, 125e-6, 250e-6, 600e-6)

def coeff(tab, coil, rho_max, n=200):
    z0, z1 = tab.z_lines[0], tab.z_lines[-1]; zf = z1 + 0.05
    rho = np.linspace(rho_max / n, rho_max, n)
    rays = dict(x=rho, y=np.zeros(n), z=np.full(n, z0), nx=np.zeros(n), ny=np.zeros(n), nz=np.ones(n), kq=np.full(n, kq))
    col = Column([tab], z_source=z0, z_end=zf + 1e-4, tube_radius=tab.r_track); col.add_monitor("f", zf)
    col.set_excitation({c: (EX[c] if c == coil else 0.0) for c in tab.coil_names})
    x, y, nx, ny, nz, s, ok = col.trace(rays, tol_x=1e-13, tol_n=1e-12).at("f")
    r = np.hypot(x, y); nr = (x * nx + y * ny) / r; zc = zf - r / (nr / nz); m = ok & np.isfinite(zc)
    A = np.stack([np.ones(m.sum()), rho[m] ** 2, rho[m] ** 4], 1)
    return -np.linalg.lstsq(A, zc[m], rcond=None)[0][1]

res = {}
for refine, cache in ((2.0, "cache"), (4.0, sys.argv[1] + "/cache_r4"), (6.0, sys.argv[1] + "/cache_r6")):
    t0 = time.perf_counter(); tabs = tem200.get_tables(refine, 4, cache_dir=cache, verbose=False)
    print(f"refine {refine:g} (tables {time.perf_counter()-t0:.0f} s)")
    for tab in tabs:
        for coil in tab.coil_names:
            C = [coeff(tab, coil, rm) for rm in RHO]
            res.setdefault(coil, {})[refine] = C
            print(f"  {coil:5s} bore el {tab.r_track/tab.nr*1e6:4.0f} um | " + "  ".join(f"{rm*1e6:4.0f}um:{c:8.1f}" for rm, c in zip(RHO, C)))
print("\nrelative to refine 6 at the same beam radius:")
for coil, d in res.items():
    print(f"  {coil:5s} refine 2: " + " ".join(f"{a/b-1:+.3f}" for a, b in zip(d[2.0], d[6.0])) + "   refine 4: " + " ".join(f"{a/b-1:+.3f}" for a, b in zip(d[4.0], d[6.0])))
json.dump({k: {str(r): v for r, v in d.items()} for k, d in res.items()}, open(sys.argv[1] + "/fixed_windows.json", "w"), indent=1)

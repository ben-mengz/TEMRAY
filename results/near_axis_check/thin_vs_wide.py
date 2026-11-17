"""Thin vs wide-beam longitudinal aberration of each lens of the tem200 column (Part B tables)."""
import sys, json, time
import numpy as np
sys.path.insert(0, ".")
from temray import tem200
from temray.column import Column
from temray.constants import kinematics

refine = float(sys.argv[1]); cache = sys.argv[2]
EX = json.load(open("results/summary.json"))["excitations"]
kq = kinematics(200e3)["kq"]
t0 = time.perf_counter()
tabs = tem200.get_tables(refine, 4, cache_dir=cache, verbose=False)
print(f"refine {refine}: tables ready in {time.perf_counter()-t0:.0f} s")

def coeff(tab, coil, rho_max, n=300):
    z0, z1 = tab.z_lines[0], tab.z_lines[-1]; zf = z1 + 0.05
    rho = np.linspace(rho_max / n, rho_max, n)
    rays = dict(x=rho, y=np.zeros(n), z=np.full(n, z0), nx=np.zeros(n), ny=np.zeros(n), nz=np.ones(n), kq=np.full(n, kq))
    col = Column([tab], z_source=z0, z_end=zf + 1e-4, tube_radius=tab.r_track)
    col.add_monitor("f", zf)
    col.set_excitation({c: (EX[c] if c == coil else 0.0) for c in tab.coil_names})
    x, y, nx, ny, nz, s, ok = col.trace(rays, tol_x=1e-12, tol_n=1e-11).at("f")
    r = np.hypot(x, y); nr = (x * nx + y * ny) / r
    zc = zf - r / (nr / nz)                       # (virtual) axis crossing of the exit asymptote
    m = ok & np.isfinite(zc)
    if m.sum() < 20:
        return np.nan, np.nan
    A = np.stack([np.ones(m.sum()), rho[m] ** 2, rho[m] ** 4, rho[m] ** 6], 1)
    c = np.linalg.lstsq(A, zc[m], rcond=None)[0]
    return c[0], -c[1]                             # paraxial crossing, coefficient of rho^2 (m^-1)

for tab in tabs:
    h_r = tab.r_track / tab.nr                     # radial FE element size in the bore (structured grid)
    for coil in tab.coil_names:
        row = []
        for rho_max in (0.25 * h_r, 2 * h_r, 0.15 * tab.r_track):
            zp, C = coeff(tab, coil, rho_max)
            row.append((rho_max, C))
        Cw = row[-1][1]
        print(f"  {coil:5s} NI {EX[coil]:8.1f}  bore element {h_r*1e6:5.0f} um  z_par {zp*1e3:9.3f} mm  "
              + "  ".join(f"rho<={rm*1e6:6.0f}um: {C:10.4g}" for rm, C in row)
              + f"   thin/wide-1 = {row[0][1]/Cw-1:+.2e}")

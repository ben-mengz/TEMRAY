"""Beam transport through the 1.5 m, 200 kV column for a 1 nA x 1 s exposure of 1 um^2.

    python run_column.py [--rays 200000] [--backend cpu|cuda] [--refine 2] [--stride 4]
"""
import argparse, json, time
import numpy as np

from temray import tem200, optics
from temray.constants import kinematics, QE
from temray.source import make_rays, dose_report, exposure_electrons
from temray import kernel as K

ap = argparse.ArgumentParser()
ap.add_argument("--rays", type=int, default=200_000)
ap.add_argument("--backend", default="cpu")
ap.add_argument("--refine", type=float, default=2.0)
ap.add_argument("--stride", type=int, default=4)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--out", default="results")
args = ap.parse_args()

T0 = 200e3
kin = kinematics(T0)
print(f"200 keV electron: gamma={kin['gamma']:.6f} beta={kin['beta']:.6f} B*rho={kin['brho']*1e3:.5f} mT m")

# ---- fields ---------------------------------------------------------------
t0 = time.perf_counter()
tabs = tem200.get_tables(args.refine, args.stride)
print(f"field tables ready in {time.perf_counter() - t0:.1f} s (cached after the first run)")

# ---- optics ---------------------------------------------------------------
col = tem200.make_column(tabs)
ex, info = optics.design(col, kin["kq"])
col = tem200.make_column(tabs, z_objective_aperture=info["z_bfp"])
col.set_excitation(ex)
alpha_core = 1.25 * info["alpha_accept"]
pilot = make_rays(20000, alpha_core=alpha_core, core_fraction=1.0, seed=1)
ex = optics.trim_c2(col, ex, pilot, target_area=1e-12)
peak = {}
for t in tabs:
    for k, n in enumerate(t.coil_names):
        peak[n] = (abs(ex[n]) * t.info["bq99_iron_per_At"][k], abs(ex[n]) * t.info["bmax_iron_per_At"][k])
print("|B| in iron, linear mu_r (99th percentile by area / singular pole-corner peak):")
print("   " + "  ".join(f"{k} {a:.2f}/{b:.2f} T" for k, (a, b) in peak.items()))

# ---- weighted representative rays -----------------------------------------
N_E = exposure_electrons(1e-9, 1.0)
rays = make_rays(args.rays, alpha_max=1.5e-3, alpha_core=alpha_core, core_fraction=0.9, seed=args.seed)
col.trace({k: v[:64] for k, v in rays.items()}, backend=args.backend)          # compile
res = col.trace(rays, backend=args.backend)
sec = res.stats["seconds"]
w = rays["w"]
out = res.outcomes(w)
x, y, nx, ny, nz, s, ok = res.at("specimen")
d = dose_report(x, y, w, ok, N_E)
X, Y, *_, okS = res.at("end")

print(f"\n{args.rays} rays on {args.backend}: {sec:.2f} s  "
      f"({args.rays / sec:,.0f} rays/s, {(res.nacc.sum() + res.nrej.sum()) * 3 / sec / 1e6:.1f} M field pushes/s)")
print("fate of the emitted cone (weighted fractions):")
for k, v in out.items():
    print(f"   {k:28s} {v:.6f}")
print(f"\nexposure: 1 nA x 1 s = {N_E:.4e} electrons at the specimen")
print(f"   rays reaching specimen      {d['n_rays']}  ({d['electrons_per_ray']:.3e} electrons per ray)")
print(f"   illuminated radius (edge)   {d['r_max']*1e6:.4f} um   rms radius {d['r_rms']*1e6:.4f} um")
print(f"   area  2*pi*r_rms^2          {d['area_rms_disc']*1e12:.4f} um^2   (pi*r_edge^2 = {d['area_edge']*1e12:.4f} um^2)")
print(f"   mean dose                   {d['mean_dose_rms_disc']:.2f} e/A^2   (edge-area: {d['mean_dose_edge']:.2f} e/A^2)")
frac_spec = w[ok].sum()
print(f"   source current in the 1.5 mrad cone needed: {1e-9 / frac_spec * 1e9:.1f} nA "
      f"({1e-9 / frac_spec / (np.pi * 1.5e-3**2) * 1e3:.2f} mA/sr)")
conv = np.hypot(nx[ok], ny[ok]).max()
print(f"   convergence semi-angle at specimen {conv*1e3:.3f} mrad")
print(f"screen: {okS.sum()} rays, rms radius {np.sqrt(np.average(X[okS]**2 + Y[okS]**2, weights=w[okS]))*1e3:.3f} mm "
      f"(paraxial magnification {abs(info['magnification']):.0f}x)")
drift = res.norm_drift()
dE = drift.max() * (kin["gamma"]**2 - 1) / kin["gamma"] * 510998.95
print(f"energy conservation: max | |p|/p0 - 1 | = {drift.max():.2e}  (= {dE:.1e} eV of 200 keV)")
tr = res.status == K.DONE
print(f"steps per transmitted ray: {res.nacc[tr].mean():.0f} accepted, {res.nrej[tr].mean():.0f} rejected")

import os
os.makedirs(args.out, exist_ok=True)
summary = dict(rays=args.rays, backend=args.backend, seconds=sec, excitations=ex, design=info,
               outcomes=out, n_electrons=N_E,
               dose={k: (float(v) if np.isscalar(v) else None) for k, v in d.items()
                     if k not in ("dose_map", "centroid")},
               max_norm_drift=float(drift.max()), peak_B_iron=peak)
json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1, default=float)
np.savez_compressed(os.path.join(args.out, "planes.npz"), xs=x[ok], ys=y[ok], ws=w[ok] * d["e_per_weight"],
                    X=X[okS], Y=Y[okS], wS=w[okS], dose_map=d["dose_map"], extent=d["extent"],
                    centroid=np.array(d["centroid"]))

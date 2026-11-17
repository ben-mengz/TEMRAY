"""Parametrised lens: parameters in, field out (and optionally traced in the column).

    python run_lens.py params/ppt_lens_80mm.json --NI 2000
    python run_lens.py params/ppt_lens_80mm.json --as-objective --rays 20000

The parameter file is LensParams.to_dict() (lengths in mm, see temray/lens.py).
Writes <out>/<name>_field.npz (axis field and the field table), <name>.png and
<name>.json.  With --as-objective the lens replaces OBJ of the 200 kV example
column (its gap centre is moved to tem200.Z_OBJ), the excitations are
re-designed and rays are traced as in run_column.py.
"""
import argparse, json, os
import numpy as np

from temray.lens import LensParams
from temray.fem import solve_lens
from temray.column import Column
from temray.paraxial import transfer
from temray.constants import kinematics, MU0

ap = argparse.ArgumentParser()
ap.add_argument("params")
ap.add_argument("--NI", type=float, default=2000.0, help="excitation [ampere-turns]")
ap.add_argument("--kV", type=float, default=200.0)
ap.add_argument("--refine", type=float, default=2.0)
ap.add_argument("--out", default="results/lens")
ap.add_argument("--as-objective", action="store_true")
ap.add_argument("--rays", type=int, default=20000)
args = ap.parse_args()

p = LensParams.load(args.params)
if args.as_objective:
    from temray import tem200
    p.name, p.z_c = "OBJ", tem200.Z_OBJ
kq = kinematics(args.kV * 1e3)["kq"]
os.makedirs(args.out, exist_ok=True)

tab = solve_lens(p, refine=args.refine)
NI = args.NI
coef = tab.coef({p.name: NI}, "smooth")
z = np.linspace(tab.z_lines[0], tab.z_lines[-1], 4001)
bz = tab.axis_field(coef, z)
col = Column([tab], z_source=tab.z_lines[0] - 1e-3, z_end=tab.z_lines[-1] + 1e-3, tube_radius=tab.r_track)
col.set_excitation({p.name: NI})
M, th = transfer(col, tab.z_lines[0], tab.z_lines[-1], kq)
f = -1.0 / M[1, 0]
z_f = tab.z_lines[-1] - M[0, 0] / M[1, 0]            # image-side focus of a parallel beam
fwhm = np.ptp(z[bz >= 0.5 * bz.max()])
summary = dict(name=p.name, NI=NI, kV=args.kV, refine=args.refine,
               peak_axis_B=float(bz.max()), z_peak=float(z[bz.argmax()]), fwhm=float(fwhm),
               ampere_check=float(np.trapezoid(bz, z) / (MU0 * NI)),
               focal_length=f, image_focus_z=z_f, larmor_rotation_deg=float(np.degrees(th)),
               iron_B_99pct=tab.info["bq99_iron_per_At"][0] * NI, iron_B_max=tab.info["bmax_iron_per_At"][0] * NI,
               mesh=dict(elements=tab.info["nel"], dofs=tab.info["ndof"], z_knots=tab.info["nknots"]))
print(json.dumps(summary, indent=1))
print("note: iron is linear (mu_r = %g); iron |B| above ~2 T would saturate in a real lens" % p.mur)
np.savez_compressed(os.path.join(args.out, f"{p.name}_field.npz"), z=z, Bz_axis=bz, NI=NI,
                    smooth=coef, smooth_z=tab.smooth_z, r_track=tab.r_track, nr=tab.nr)
json.dump(summary, open(os.path.join(args.out, f"{p.name}.json"), "w"), indent=1, default=float)

# --- figure: geometry + |B| map + axis field ----------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

polys = p.polygons()
fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw=dict(width_ratios=[1.1, 1]))
a = ax[0]
for P in polys["iron"]:
    a.add_patch(Polygon(P * 1e3, closed=True, fc="#9aa3ad", ec="k", lw=0.8, label="iron"))
for n, P in polys["coil"].items():
    a.add_patch(Polygon(P * 1e3, closed=True, fc="#d9a066", ec="k", lw=0.8, label=f"coil {n}"))
rr = np.linspace(0, tab.r_track, 40)
zz = np.linspace(tab.z_lines[0], tab.z_lines[-1], 600)
R_, Z_ = np.meshgrid(rr, zz)
br, bzz = tab.eval_smooth(coef, R_.ravel(), Z_.ravel())
im = a.pcolormesh(R_ * 1e3, (Z_ - p.z_c) * 1e3, np.hypot(br, bzz).reshape(R_.shape), shading="auto", cmap="viridis")
fig.colorbar(im, ax=a, label="|B| in the tracking bore (T)")
a.axvline(0, color="k", ls="--", lw=0.8)
a.set_xlim(-2, (p.r_out + p.margin_r) * 1e3)
a.set_ylim((tab.z_lines[-1] - p.z_c) * 1e3, (tab.z_lines[0] - p.z_c) * 1e3)    # beam goes down
a.set_aspect("equal")
a.set_xlabel("r (mm)"); a.set_ylabel("z - z_c (mm), beam direction down")
a.set_title(f"{p.name}: geometry from parameters")
h, l = a.get_legend_handles_labels()
a.legend(h[:2], l[:2], loc="lower right", fontsize=8)
b = ax[1]
b.plot((z - p.z_c) * 1e3, bz, lw=1.5)
b.set_xlabel("z - z_c (mm)"); b.set_ylabel("on-axis B_z (T)")
b.set_title(f"NI = {NI:g} A-t: peak {bz.max():.3f} T, f = {f*1e3:.2f} mm at {args.kV:g} kV")
b.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(args.out, f"{p.name}.png"), dpi=130)
print("written", os.path.join(args.out, f"{p.name}.png"))

# --- optional: use it as the objective of the example column -------------------
if args.as_objective:
    from temray import tem200, optics
    from temray.source import make_rays, dose_report, exposure_electrons
    tabs = [t for t in tem200.get_tables(2.0, 4) if t.name != "OBJ"] + [tab]
    tabs.sort(key=lambda t: t.z_lines[0])
    col = tem200.make_column(tabs)
    ex, info = optics.design(col, kq)
    col = tem200.make_column(tabs, z_objective_aperture=info["z_bfp"])
    col.set_excitation(ex)
    alpha_core = 1.25 * info["alpha_accept"]
    pilot = make_rays(20000, alpha_core=alpha_core, core_fraction=1.0, seed=1)
    ex = optics.trim_c2(col, ex, pilot, target_area=1e-12)
    rays = make_rays(args.rays, alpha_max=1.5e-3, alpha_core=alpha_core, core_fraction=0.9, seed=7)
    col.trace({k: v[:64] for k, v in rays.items()})
    res = col.trace(rays)
    out = res.outcomes(rays["w"])
    x, y, nx, ny, nz, s, ok = res.at("specimen")
    d = dose_report(x, y, rays["w"], ok, exposure_electrons(1e-9, 1.0))
    col_sum = dict(excitations=ex, design=info, outcomes=out, seconds=res.stats["seconds"],
                   specimen_r_rms=d["r_rms"], mean_dose=d["mean_dose_rms_disc"],
                   iron_B_99pct_OBJ=tab.info["bq99_iron_per_At"][0] * ex["OBJ"],
                   iron_B_max_OBJ=tab.info["bmax_iron_per_At"][0] * ex["OBJ"])
    print(json.dumps(col_sum, indent=1, default=float))
    json.dump(col_sum, open(os.path.join(args.out, "column_with_lens.json"), "w"), indent=1, default=float)

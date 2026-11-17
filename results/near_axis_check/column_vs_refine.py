"""run_column.py's pipeline (design, C2 trim, weighted rays, dose) on tables of different refine."""
import sys, json, time
import numpy as np
sys.path.insert(0, ".")
from temray import tem200, optics
from temray.constants import kinematics
from temray.source import make_rays, dose_report, exposure_electrons
kin = kinematics(200e3); N_E = exposure_electrons(1e-9, 1.0)
out = {}
for refine, cache in ((2.0, "cache"), (4.0, sys.argv[1] + "/cache_r4"), (6.0, sys.argv[1] + "/cache_r6")):
    t0 = time.perf_counter()
    tabs = tem200.get_tables(refine, 4, cache_dir=cache, verbose=False)
    col = tem200.make_column(tabs)
    ex, info = optics.design(col, kin["kq"])
    col = tem200.make_column(tabs, z_objective_aperture=info["z_bfp"]); col.set_excitation(ex)
    alpha_core = 1.25 * info["alpha_accept"]
    pilot = make_rays(20000, alpha_core=alpha_core, core_fraction=1.0, seed=1)
    ex = optics.trim_c2(col, ex, pilot, target_area=1e-12)
    rays = make_rays(50000, alpha_max=1.5e-3, alpha_core=alpha_core, core_fraction=0.9, seed=7)
    col.trace({k: v[:64] for k, v in rays.items()})
    res = col.trace(rays)
    o = res.outcomes(rays["w"])
    x, y, nx, ny, nz, s, ok = res.at("specimen")
    d = dose_report(x, y, rays["w"], ok, N_E)
    conv = float(np.hypot(nx[ok], ny[ok]).max())
    r = dict(ex={k: float(v) for k, v in ex.items()}, c2_focus=info["c2_focus"], alpha_accept=info["alpha_accept"],
             magnification=info["magnification"], transmitted=o["transmitted"], c2_ap=o.get("aperture:C2 aperture"),
             r_rms_um=d["r_rms"] * 1e6, r_max_um=d["r_max"] * 1e6, dose=d["mean_dose_rms_disc"], conv_mrad=conv * 1e3,
             seconds=time.perf_counter() - t0)
    out[refine] = r
    print(f"refine {refine:g} [{r['seconds']:.0f} s]: C2 {r['ex']['C2']:.4f} A-t (focus {r['c2_focus']:.4f}), OBJ {r['ex']['OBJ']:.3f}, "
          f"INT2 {r['ex']['INT2']:.3f} | transmitted {r['transmitted']:.5f}, C2-ap {r['c2_ap']:.5f} | r_rms {r['r_rms_um']:.4f} um, "
          f"r_max {r['r_max_um']:.4f} um, dose {r['dose']:.2f} e/A2, conv {r['conv_mrad']:.4f} mrad, |M| {abs(r['magnification']):.1f}", flush=True)
json.dump(out, open(sys.argv[1] + "/column_vs_refine.json", "w"), indent=1, default=float)

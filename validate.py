"""Validation suite: fields, pusher, trajectory convergence, apertures, energy, backends.

    python validate.py            (about 3-4 minutes on 2 cores; writes results/validation.json)
"""
import json, os, subprocess, sys, time
import numpy as np

from temray import tem200, optics, kernel as K
from temray.constants import kinematics, MU0, C, ME, QE
from temray.geometry import Circuit
from temray.fields import solve_circuit
from temray.column import Column
from temray.paraxial import transfer
from temray.source import make_rays

R = {}
kin = kinematics(200e3)
kq = kin["kq"]


def head(s):
    print("\n" + "=" * 78 + "\n" + s + "\n" + "=" * 78)


# ---------------------------------------------------------------------------
head("1. Field solver vs analytic on-axis field of an air-cored thick solenoid")
r1, r2, L = 10e-3, 15e-3, 10e-3


def b_analytic(z, NI=1.0):
    J = NI / ((r2 - r1) * L)
    f = lambda s: s * np.log((r2 + np.hypot(r2, s)) / (r1 + np.hypot(r1, s)))
    return 0.5 * MU0 * J * (f(z + L / 2) - f(z - L / 2))


R["solenoid"] = {}
for box in (0.1, 0.2, 0.4):
    c = Circuit("AIR", z_min=-box, z_max=box, r_max=box, r_track=5e-3, hz_min=0.25e-3,
                hz_max=box / 15, hr_max=box / 15, focus=[(-L / 2, L / 2)])
    c.add_coil("coil", r1, r2, -L / 2, L / 2)
    tab = solve_circuit(c, verbose=False)
    z = np.linspace(-0.03, 0.03, 601)
    err = {}
    for mode in ("fe", "smooth"):
        b = tab.axis_field(tab.coef({"coil": 1.0}, mode), z)
        err[mode] = float(np.abs(b - b_analytic(z)).max() / b_analytic(0.0))
    R["solenoid"][box] = err
    print(f"  box half-size {box*1e3:4.0f} mm: max |B - B_exact| / B_0 = {err['fe']:.2e} (FE)  "
          f"{err['smooth']:.2e} (smooth table)   [{tab.info['nel']} elements, CG its {tab.info['cg_iters']}]")
print("  -> dominated by the flux-confining box until the ~1e-4 discretisation level of this test mesh")

# ---------------------------------------------------------------------------
head("2. Column field tables (refine 2, z-stride 4)")
tabs = tem200.get_tables()
col0 = tem200.make_column(tabs)
ex, info = optics.design(col0, kq, verbose=False)
col = tem200.make_column(tabs, z_objective_aperture=info["z_bfp"])
col.set_excitation(ex)
c = tem200.circuits(2.0)[1]
tab, fe = solve_circuit(c, verbose=False, return_fe=True, z_stride=4)
mesh, gfu, Br, Bz = fe[0]
rng = np.random.default_rng(0)
r = rng.uniform(0, c.r_track, 20000)
z = rng.uniform(c.z_min + 1e-5, c.z_max - 1e-5, 20000)
cf, cs = tab.coef({"OBJ": 1.0}), tab.coef({"OBJ": 1.0}, "smooth")
bf = tab.eval(cf, r, z)
pts = mesh(r, z)
e_tab = max(np.abs(bf[0] - Br(pts).ravel()).max(), np.abs(bf[1] - Bz(pts).ravel()).max()) / np.abs(bf[1]).max()
near = r < 0.5e-3
bs = tab.eval_smooth(cs, r[near], z[near])
e_sm = max(np.abs(bs[0] - bf[0][near]).max(), np.abs(bs[1] - bf[1][near]).max()) / np.abs(bf[1]).max()
print(f"  OBJ: per-triangle polynomial table vs NGSolve FE field: max rel. diff {e_tab:.1e}")
print(f"  OBJ: smooth (C2-spline) table vs FE field for r < 0.5 mm:  max rel. diff {e_sm:.1e}")
R["table_vs_fe"] = float(e_tab); R["smooth_vs_fe_near_axis"] = float(e_sm)
x = rng.uniform(-2e-3, 2e-3, 5000); y = rng.uniform(-2e-3, 2e-3, 5000)
zz = rng.uniform(0.44, 0.57, 5000)
colk = Column([tab], z_end=0.7); colk.set_excitation({"OBJ": 1.0})
bk = K.bfield_points(0, x, y, zz, *colk._static[6:])
bn = tab.eval_smooth(cs, np.hypot(x, y), zz)
e_k = max(np.abs(bk[:, 0] - bn[0] * x / np.hypot(x, y)).max(), np.abs(bk[:, 2] - bn[1]).max()) / np.abs(bn[1]).max()
print(f"  tracking-kernel lookup (Cartesian) vs numpy reference:    max rel. diff {e_k:.1e}")
R["kernel_lookup"] = float(e_k)
R["domains"] = {}
print("  per circuit: Ampere check, residual field where the domain meets a drift, iron flux density")
for t, ct in zip(tabs, col._coef_tabs):
    zz = np.linspace(t.z_lines[0], t.z_lines[-1], 40001)
    B = t.axis_field(ct, zz)
    NI = sum(ex[n] for n in t.coil_names)
    rr = np.linspace(0, t.r_track * 0.999, 60)
    edge = 0.0
    for ze in (t.z_lines[0] + 1e-9, t.z_lines[-1] - 1e-9):
        br, bz = t.eval_smooth(ct, rr, np.full_like(rr, ze))
        edge = max(edge, np.hypot(br, bz).max())
    amp = np.trapezoid(B, zz) / (MU0 * NI)
    R["domains"][t.name] = dict(ampere=float(amp), B_peak=float(np.abs(B).max()), B_edge=float(edge))
    print(f"    {t.name:5s} int B_z dz / (mu0 NI) = {amp:.4f}   peak B_axis = {np.abs(B).max():.4f} T   "
          f"max |B| at domain ends = {edge:.1e} T ({edge/np.abs(B).max():.0e} of peak)")

# ---------------------------------------------------------------------------
head("3. Pusher: one kernel step vs textbook time-domain relativistic Boris; helix orders")
x0 = np.array([1.2e-3, -0.7e-3, 0.5035]); n0 = np.array([3e-3, -2e-3, 1.0]); n0 /= np.linalg.norm(n0)
h = 2e-4
st = colk._static[6:]
colk.set_excitation({"OBJ": 3800.0})
ok, xk, yk, zk, ak, bk_, ck = K._push_cpu(0, -1, *x0, *n0, h, kq, *st)
g = kin["gamma"]; v = kin["v"]; dt = h / v
u = g * v * n0
xm = x0 + (u / g) * dt / 2
Bm = K.bfield_points(0, xm[:1], xm[1:2], xm[2:3], *st)[0]
tv = (-QE) * Bm * dt / (2 * g * ME)
up = u + np.cross(u, tv)
un = u + np.cross(up, 2 * tv / (1 + tv @ tv))
gn = np.sqrt(1 + (un @ un) / C**2)
x1 = xm + (un / gn) * dt / 2
e_pos = np.abs(np.array([xk, yk, zk]) - x1).max()
e_dir = np.abs(np.array([ak, bk_, ck]) - un / np.linalg.norm(un)).max()
print(f"  |B| at the test point {np.linalg.norm(Bm):.3f} T; path-length kernel step vs (x, gamma*v, dt) Boris: "
      f"position diff {e_pos:.1e} m, direction diff {e_dir:.1e}, gamma change {abs(gn - g):.1e}")
R["boris_reference"] = dict(pos=float(e_pos), dir=float(e_dir), dgamma=float(abs(gn - g)))

from temray.fields import FieldTable
nzu, nru = 50, 8
cu = np.zeros((1, nzu, 2 * nru, 28)); cu[..., 12] = 1.0
uni = FieldTable("UNI", ["c"], np.linspace(0.1, 0.2, nzu + 1), 5e-3 / nru, nru, np.zeros((1, nzu, nru, 2, 9)),
                 {}, cu, np.linspace(0.1, 0.2, nzu + 1))
colu = Column([uni], z_end=0.3); colu.add_monitor("m", 0.2); colu.set_excitation({"c": 0.5})
al = 10e-3
ray = dict(x=np.array([1e-4]), y=np.zeros(1), nx=np.array([np.sin(al)]), ny=np.zeros(1),
           nz=np.array([np.cos(al)]), kq=np.array([kq]))
s = 0.1 / np.cos(al); om = kq * 0.5
xe = 1e-4 + 0.1 * np.tan(al) + np.sin(al) / om * np.sin(om * s); ye = np.sin(al) / om * (np.cos(om * s) - 1)
R["helix"] = {}
for extr in (False, True):
    errs = []
    for hmax in (2e-3, 1e-3, 5e-4):
        rr_ = colu.trace(ray, tol_x=1.0, tol_n=1.0, hmax=hmax, h0=hmax, extrapolate=extr, land_on_cells=False)
        xx, yy, *_ = rr_.at("m")
        errs.append(float(np.hypot(xx[0] - xe, yy[0] - ye)))
    order = np.log2(errs[0] / errs[1]), np.log2(errs[1] / errs[2])
    R["helix"]["extrapolated" if extr else "plain"] = dict(errors=errs, orders=[float(o) for o in order])
    print(f"  uniform 0.5 T helix, fixed steps 2/1/0.5 mm, {'step-doubling + extrapolation' if extr else 'plain Boris            '}: "
          f"errors {errs[0]:.2e} {errs[1]:.2e} {errs[2]:.2e} m -> observed order {order[0]:.2f}, {order[1]:.2f}")

# ---------------------------------------------------------------------------
head("4. Trajectory convergence through the whole column (4000 rays filling the C2 aperture)")
alpha_core = 1.25 * info["alpha_accept"]
ex = optics.trim_c2(col, ex, make_rays(20000, alpha_core=alpha_core, core_fraction=1.0, seed=1), verbose=False)
rays = make_rays(4000, alpha_core=alpha_core, core_fraction=1.0, seed=3)
col.trace({k: v[:8] for k, v in rays.items()})


def run(c_, **kw):
    t0 = time.perf_counter()
    r_ = c_.trace(rays, **kw)
    return r_, time.perf_counter() - t0


ref, _ = run(col, tol_x=1e-14, tol_n=1e-13, hmax=2e-4)
ref2, _ = run(col, tol_x=1e-14, tol_n=1e-13, hmax=2e-4, extrapolate=False)
xs, ys, *_ = ref.at("specimen"); xe_, ye_, *_ = ref.at("end")
a, b, *_ = ref2.at("specimen"); c_, d_, *_ = ref2.at("end")
okr = ref.status == K.DONE
print(f"  reference: tol 1e-14, {ref.nacc[okr].mean():.0f} steps/ray.  Independent reference (plain Boris, no "
      f"extrapolation) differs by {np.nanmax(np.hypot(a - xs, b - ys)):.1e} m at the specimen, "
      f"{np.nanmax(np.hypot(c_ - xe_, d_ - ye_)):.1e} m at the screen")
rms_s = np.sqrt(np.nanmean(xs**2 + ys**2)); rms_e = np.sqrt(np.nanmean(xe_**2 + ye_**2))
print(f"  beam rms radius: {rms_s*1e6:.4f} um at the specimen, {rms_e*1e3:.4f} mm at the screen")
R["convergence"] = []
print("  field   land  extrap   tol_x    steps  rej   time    max err specimen   max err screen   fate changes")
cfe = tem200.make_column(tabs, z_objective_aperture=info["z_bfp"], field_mode="fe"); cfe.set_excitation(ex)
reffe, _ = run(cfe, tol_x=1e-14, tol_n=1e-13, hmax=1e-4)
xsf, ysf, *_ = reffe.at("specimen"); xef, yef, *_ = reffe.at("end")
for mode, cc, land, extr, tols in (
        ("smooth", col, True, True, (1e-7, 1e-8, 1e-9, 1e-10, 1e-11)),
        ("smooth", col, True, False, (1e-9, 1e-10, 1e-11)),
        ("smooth", col, False, True, (1e-9, 1e-10, 1e-11)),
        ("fe", cfe, True, True, (1e-9, 1e-10, 1e-11))):
    for tol in tols:
        rr_, t = run(cc, tol_x=tol, tol_n=10 * tol, extrapolate=extr, land_on_cells=land)
        x_, y_, *_ = rr_.at("specimen"); X_, Y_, *_ = rr_.at("end")
        rx, ry, rX, rY, rs = (xs, ys, xe_, ye_, ref.status) if mode == "smooth" else (xsf, ysf, xef, yef, reffe.status)
        es = float(np.nanmax(np.hypot(x_ - rx, y_ - ry))); ee = float(np.nanmax(np.hypot(X_ - rX, Y_ - rY)))
        okk = rr_.status == K.DONE
        ch = int((rr_.status != rs).sum())
        R["convergence"].append(dict(field=mode, land=land, extrapolate=extr, tol=tol, steps=float(rr_.nacc[okk].mean()),
                                     err_specimen=es, err_screen=ee, fate_changes=ch, seconds=t))
        print(f"  {mode:6s}  {str(land):5s} {str(extr):5s}   {tol:.0e}  {rr_.nacc[okk].mean():6.0f} {rr_.nrej[okk].mean():4.0f}  {t:5.2f}s"
              f"   {es:.2e} m ({es/rms_s:.0e})   {ee:.2e} m ({ee/rms_e:.0e})   {ch}")
dfe = float(np.nanmax(np.hypot(xsf - xs, ysf - ys)))
print(f"  raw-FE-table reference vs smooth-table reference: {dfe:.2e} m at the specimen "
      f"({dfe/rms_s:.1e} of the beam radius; the FE-table reference is itself only first-order converged)")
R["fe_vs_smooth_reference"] = dfe

# ---------------------------------------------------------------------------
head("5. Full 3D tracer vs independent paraxial model (on-axis field only)")
th = 1e-6
pr = dict(x=np.zeros(2), y=np.zeros(2), nx=np.array([th, 0.0]), ny=np.zeros(2),
          nz=np.array([np.sqrt(1 - th * th), 1.0]), kq=np.full(2, kq))
colp = tem200.make_column(tabs, c2_aperture=1.0, z_objective_aperture=info["z_bfp"])
colp.set_aperture_radius("objective aperture", 1.0); colp.set_aperture_radius("SA aperture", 1.0)
colp.set_excitation(ex)
rp = colp.trace(pr, tol_x=1e-13, tol_n=1e-12)
R["paraxial"] = {}
for name, zt in (("specimen", tem200.Z_SPECIMEN), ("SA plane", tem200.Z_SA), ("end", tem200.Z_SCREEN)):
    M, theta = transfer(colp, 0.0, zt, kq, step=2e-6)
    wp = M[0, 1] * th * np.exp(1j * theta)
    X_, Y_, *_ = rp.at(name)
    w3 = X_[0] + 1j * Y_[0]
    rel = abs(w3 - wp) / abs(wp)
    R["paraxial"][name] = float(rel)
    print(f"  {name:9s} paraxial r = {abs(wp):.6e} m, rotation {np.degrees(theta):8.3f} deg | 3D tracer r = {abs(w3):.6e} m "
          f"| relative difference {rel:.1e}")
print(f"  axial ray stays on axis: |r| at screen = {np.hypot(rp.at('end')[0][1], rp.at('end')[1][1]):.1e} m")

# ---------------------------------------------------------------------------
head("6. Aperture outcomes")
rays_h = make_rays(40000, alpha_max=1.5e-3, alpha_core=alpha_core, core_fraction=0.9, seed=11)
base = col.trace(rays_h)
out = base.outcomes(rays_h["w"])
exact_gun = 1 - (100e-6 / 0.1 / 1.5e-3) ** 2
print(f"  gun aperture (field-free gap): stopped fraction {out['aperture:gun aperture']:.4f}; "
      f"geometric value 1-(r/(z*alpha))^2 = {exact_gun:.4f} (point source)")
R["outcomes"] = out; R["gun_exact"] = exact_gun
# in-field aperture: flagged rays must be exactly those whose radius at the plane exceeds R
colm = tem200.make_column(tabs, c2_aperture=1.0, z_objective_aperture=info["z_bfp"])
colm.add_monitor("at C2 aperture", 0.340); colm.set_excitation(ex)
free = colm.trace(rays_h)
xm_, ym_, *_, okm = free.at("at C2 aperture")
should_stop = okm & (np.hypot(xm_, ym_) > 50e-6)
was_stopped = (base.status == K.APERTURE) & (np.array(col.plane_labels)[np.minimum(base.ipl, len(col.plane_labels) - 1)] == "C2 aperture")
mism = int((should_stop != was_stopped).sum())
rstop = np.hypot(base.x, base.y)[was_stopped]
print(f"  C2 aperture (inside the C2 field): {was_stopped.sum()} rays stopped; independent monitor-plane run predicts "
      f"{should_stop.sum()}; mismatches {mism}; stopped rays sit at z = 0.340 exactly: "
      f"{np.abs(base.z[was_stopped] - 0.340).max():.1e} m, min radius {rstop.min()*1e6:.3f} um (> 50)")
R["c2_aperture_mismatch"] = mism
for tol in (1e-7, 1e-8, 1e-10):
    o = col.trace(rays_h, tol_x=tol, tol_n=10 * tol)
    print(f"  fates at tol {tol:.0e}: {int((o.status != base.status).sum())} of {rays_h['x'].size} rays change fate vs tol 1e-9")
stat = {}
for seed in range(5):
    rh = make_rays(40000, alpha_max=1.5e-3, alpha_core=alpha_core, core_fraction=0.9, seed=100 + seed)
    o = col.trace(rh).outcomes(rh["w"])
    for k_, v_ in o.items():
        stat.setdefault(k_, []).append(v_)
print("  sampling scatter over 5 independent 40k-ray sets (mean +- std of weighted fractions):")
for k_, v_ in stat.items():
    print(f"     {k_:26s} {np.mean(v_):.5f} +- {np.std(v_):.5f}")
R["outcome_scatter"] = {k_: [float(np.mean(v_)), float(np.std(v_))] for k_, v_ in stat.items()}

# ---------------------------------------------------------------------------
head("7. Energy conservation")
for extr in (False, True):
    rr_ = col.trace(rays, extrapolate=extr)
    dn = rr_.norm_drift().max()
    dE = dn * (kin["gamma"] ** 2 - 1) / kin["gamma"] * 510998.95
    R[f"energy_{'extrap' if extr else 'plain'}"] = float(dn)
    print(f"  {'extrapolated (renormalised)' if extr else 'plain Boris rotation       '}: max | |p|/p0 - 1 | = {dn:.1e} "
          f"-> {dE:.1e} eV on 200 keV after ~{rr_.nacc.max()} steps")

# ---------------------------------------------------------------------------
head("8. Field-model convergence (mesh refinement, objective lens at 3800 A-turns)")
prev = None
R["mesh"] = {}
for refine in (0.5, 1.0, 2.0, 3.0):
    cc = tem200.circuits(refine)[1]
    tb = solve_circuit(cc, verbose=False, z_stride=max(1, int(2 * refine)))
    cl = Column([tb], z_end=1.2); cl.set_excitation({"OBJ": 3800.0})
    M, _ = transfer(cl, cc.z_min, cc.z_max, kq)
    f = -1 / M[1, 0]
    R["mesh"][refine] = float(f)
    print(f"  refine {refine:3.1f}: {tb.info['nel']:6d} elements, CG+BDDC its {tb.info['cg_iters'][0]:4d}, {tb.info['t_total']:5.1f} s, "
          f"focal length {f*1e3:.5f} mm" + ("" if prev is None else f"   change {f/prev-1:+.1e}"))
    prev = f
t1 = tem200.get_tables(1.0, 2, verbose=False)
c1 = tem200.make_column(t1, z_objective_aperture=info["z_bfp"]); c1.set_excitation(ex)
r1_ = c1.trace(rays); x1_, y1_, *_ = r1_.at("specimen")
r2_ = col.trace(rays); x2_, y2_, *_ = r2_.at("specimen")
print(f"  same excitations, refine 1 vs refine 2 tables: beam rms radius at specimen {np.sqrt(np.nanmean(x1_**2+y1_**2))*1e6:.4f} vs "
      f"{np.sqrt(np.nanmean(x2_**2+y2_**2))*1e6:.4f} um (defocused spot: very sensitive to lens strength; re-trim C2 per table)")

# ---------------------------------------------------------------------------
head("9. Combined solve for lenses sharing iron (C1 + C2)")
cc = tem200.circuits(2.0)[0]
import copy
iso = []
for keep in (0, 1):
    ci = copy.deepcopy(cc)
    # isolated lens: drop the other lens (its poles become air), keep only this coil
    zmid = 0.250
    ci.rects = [copy.deepcopy(r_) for r_ in cc.rects if (r_.z1 <= zmid + 1e-9 if keep == 0 else r_.z0 >= zmid - 1e-9)]
    ci.coil_names = [cc.coil_names[keep]]
    for r_ in ci.rects:
        if r_.kind == "coil":
            r_.coil = 0
    iso.append(solve_circuit(ci, verbose=False, z_stride=4))
comb = tabs[0]
zz = np.linspace(cc.z_min, cc.z_max, 8001)
Bc = comb.axis_field(comb.coef({"C1": ex["C1"], "C2": ex["C2"]}, "smooth"), zz)
Bi = iso[0].axis_field(iso[0].coef({"C1": ex["C1"]}, "smooth"), zz) + iso[1].axis_field(iso[1].coef({"C2": ex["C2"]}, "smooth"), zz)
d = np.abs(Bc - Bi).max() / np.abs(Bc).max()
cA = Column([comb], z_end=1.0); cA.set_excitation({"C1": ex["C1"], "C2": ex["C2"]})
MA, _ = transfer(cA, cc.z_min, cc.z_max, kq)


class _Sum:  # paraxial matrix for the superposed isolated fields
    tables = [comb]
    def axis_B(self, z):
        return np.interp(z, zz, Bi)


MB, _ = transfer(_Sum(), cc.z_min, cc.z_max, kq)
print(f"  on-axis field, combined solve vs sum of two isolated-lens solves: max difference {d:.1e} of peak")
print(f"  condenser-doublet optical power -C: combined {-MA[1,0]:.4f} 1/m, superposed isolated {-MB[1,0]:.4f} 1/m "
      f"({(MB[1,0]/MA[1,0]-1)*100:+.2f} %)")
R["combined_vs_isolated"] = dict(max_field_diff=float(d), f_combined=float(-1 / MA[1, 0]), f_isolated=float(-1 / MB[1, 0]))

# ---------------------------------------------------------------------------
head("10. CUDA code path (Numba CUDA simulator; no GPU in this environment)")
json.dump(dict(ex=ex, z_bfp=float(info["z_bfp"]), alpha_core=float(alpha_core)), open("results/_cuda_cfg.json", "w"))
env = dict(os.environ, NUMBA_ENABLE_CUDASIM="1", PYTHONPATH=os.getcwd())
p = subprocess.run([sys.executable, "cuda_check.py", "results/_cuda_cfg.json"], capture_output=True, text=True, env=env)
try:
    cu = json.loads(p.stdout.strip().splitlines()[-1])
    R["cuda_sim"] = cu
    print(f"  24 rays, CUDA kernel + chunked regrouping driver vs CPU backend: fates identical = {cu['status_equal']}, "
          f"step counts identical = {cu['steps_equal']}, max screen-position difference {cu['max_diff']:.1e} m, "
          f"{cu['chunks']} chunks, {cu['n_done']} rays transmitted")
except Exception:
    print("  CUDA simulator run failed:\n", p.stdout[-2000:], p.stderr[-2000:])

# ---------------------------------------------------------------------------
head("11. Throughput (this machine)")
import numba
big = make_rays(100_000, alpha_max=1.5e-3, alpha_core=alpha_core, core_fraction=0.9, seed=2)
for th_ in sorted({1, numba.config.NUMBA_NUM_THREADS}):
    rr_ = col.trace(big, threads=th_)
    t = rr_.stats["seconds"]
    npush = 3 * (rr_.nacc.sum() + rr_.nrej.sum())
    R[f"throughput_{th_}"] = dict(seconds=t, rays_per_s=1e5 / t, pushes_per_s=float(npush / t))
    print(f"  {th_} thread(s): 100k rays in {t:.2f} s = {1e5/t:,.0f} rays/s, {npush/t/1e6:.1f} M Boris pushes/s; "
          f"tables on device: {col.table_bytes()/1e6:.1f} MB")

os.makedirs("results", exist_ok=True)
json.dump(R, open("results/validation.json", "w"), indent=1, default=float)
print("\nwrote results/validation.json")

"""Validate the mixed-precision GPU path against the float64 CPU reference and
time it against the float64 GPU path.

    python run_gpu_precision.py                       # parity on 20k rays, timing on 200k and 1M
    python run_gpu_precision.py --parity 2000 --sizes 20000

Writes results/gpu_precision.json.
"""
import argparse, json, time
import numpy as np

from temray import tem200
from temray.source import make_rays

ap = argparse.ArgumentParser()
ap.add_argument("--parity", type=int, default=20_000)
ap.add_argument("--sizes", type=int, nargs="*", default=[200_000, 1_000_000])
ap.add_argument("--chunks", type=int, nargs="*", default=[4, 8, 16, 32])
args = ap.parse_args()

S = json.load(open("results/summary.json"))
col = tem200.make_column(tem200.get_tables(), z_objective_aperture=S["design"]["z_bfp"])
col.set_excitation(S["excitations"])
alpha_core = 1.25 * S["design"]["alpha_accept"]
mk = lambda n, seed: make_rays(n, alpha_max=1.5e-3, alpha_core=alpha_core, core_fraction=0.9, seed=seed)
out = dict(parity={}, timing=[])

# ---- accuracy ---------------------------------------------------------------
rays = mk(args.parity, 5)
small = {k: v[:256] for k, v in rays.items()}
for p in ("double", "mixed"):
    col.trace(small, backend="cuda", precision=p)          # compile
col.trace(small, backend="cpu")
ref = col.trace(rays, backend="cpu")
tight = col.trace(rays, backend="cpu", tol_x=1e-14, tol_n=1e-13)   # integrator-error yardstick


def diff(a, b, plane):
    xa, ya, *_ = a.at(plane); xb, yb, *_ = b.at(plane)
    d = np.hypot(xa - xb, ya - yb)
    d = d[np.isfinite(d)]
    return float(d.max()) if d.size else 0.0, float(np.sqrt(np.mean(d**2))) if d.size else 0.0


def rms_radius(r, plane):
    x, y, *_, ok = r.at(plane)
    w = rays["w"][ok]
    return float(np.sqrt(np.sum(w * (x[ok]**2 + y[ok]**2)) / w.sum()))


print(f"accuracy on {args.parity} rays, reference = CPU float64 at default tolerance")
print(f"   {'':22s}{'fate flips':>11s}{'max spec':>11s}{'rms spec':>11s}{'max screen':>12s}{'rms screen':>12s}{'|p| drift':>10s}")
rows = {"CPU tol=1e-14 (truth)": tight}
rows["GPU double"] = col.trace(rays, backend="cuda", precision="double")
rows["GPU mixed"] = col.trace(rays, backend="cuda", precision="mixed")
for name, r in rows.items():
    flips = int((ref.status != r.status).sum())
    ms, rs = diff(ref, r, "specimen"); me, re_ = diff(ref, r, "end")
    nd = float(r.norm_drift().max())
    out["parity"][name] = dict(fate_flips=flips, max_spec_m=ms, rms_spec_m=rs, max_screen_m=me,
                               rms_screen_m=re_, norm_drift=nd, rms_radius_spec_m=rms_radius(r, "specimen"),
                               outcomes=r.outcomes(rays["w"]))
    print(f"   {name:22s}{flips:11d}{ms:11.2e}{rs:11.2e}{me:12.2e}{re_:12.2e}{nd:10.1e}")
print(f"   beam rms radius at specimen: CPU {rms_radius(ref, 'specimen')*1e6:.6f} um, "
      f"GPU mixed {rms_radius(rows['GPU mixed'], 'specimen')*1e6:.6f} um")
for k, v in ref.outcomes(rays["w"]).items():
    print(f"   {k:28s} cpu {v:.6f}   gpu mixed {out['parity']['GPU mixed']['outcomes'].get(k, 0.0):.6f}")

# ---- timing -----------------------------------------------------------------
print("\nthroughput:")
for n in args.sizes:
    rays = mk(n, 9)
    rc = col.trace(rays, backend="cpu")
    tc = rc.stats["seconds"]
    print(f"   {n:>9,d} rays  CPU float64       : {tc:7.2f} s  {n/tc:>10,.0f} rays/s")
    row = dict(rays=n, cpu_s=tc, gpu={})
    for p in ("double", "mixed"):
        for ch in args.chunks:
            if p == "double" and ch not in (8,):
                continue                                      # already measured in gpu_bench.json
            t0 = time.perf_counter()
            rg = col.trace(rays, backend="cuda", precision=p, chunk=ch)
            tg = rg.stats["seconds"]
            row["gpu"][f"{p}/{ch}"] = dict(seconds=tg, launches=rg.stats["chunks"])
            print(f"   {'':>9s}       GPU {p:6s} chunk {ch:3d}: {tg:7.2f} s  {n/tg:>10,.0f} rays/s"
                  f"  ({tc/tg:.2f}x CPU, {rg.stats['chunks']} launches)")
    out["timing"].append(row)

json.dump(out, open("results/gpu_precision.json", "w"), indent=1)
print("\nwrote results/gpu_precision.json")

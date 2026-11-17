"""Check the persistent-pool GPU scheduler against the CPU and the host-regroup
driver, then sweep its settings.

    python run_gpu_pool.py                              # parity 20k, sweep on 200k, final on 1M
    python run_gpu_pool.py --parity 2000 --sweep 20000 --final

Writes results/gpu_pool.json.
"""
import argparse, json, itertools
import numpy as np

from temray import tem200
from temray.source import make_rays

ap = argparse.ArgumentParser()
ap.add_argument("--parity", type=int, default=20_000)
ap.add_argument("--sweep", type=int, default=200_000)
ap.add_argument("--final", type=int, nargs="*", default=[200_000, 1_000_000])
ap.add_argument("--chunks", type=int, nargs="*", default=[2, 4, 8, 16])
ap.add_argument("--bps", type=int, nargs="*", default=[4, 8, 16])
args = ap.parse_args()

S = json.load(open("results/summary.json"))
col = tem200.make_column(tem200.get_tables(), z_objective_aperture=S["design"]["z_bfp"])
col.set_excitation(S["excitations"])
alpha_core = 1.25 * S["design"]["alpha_accept"]
mk = lambda n, seed: make_rays(n, alpha_max=1.5e-3, alpha_core=alpha_core, core_fraction=0.9, seed=seed)
out = dict(parity={}, sweep=[], final=[])

# ---- parity: the scheduler must not change any result -----------------------
rays = mk(args.parity, 5)
small = {k: v[:256] for k, v in rays.items()}
for p in ("double", "mixed"):
    for s in ("pool", "regroup"):
        col.trace(small, backend="cuda", precision=p, schedule=s)        # compile
ref = col.trace(rays, backend="cpu")


def maxdiff(a, b, plane):
    xa, ya, *_ = a.at(plane); xb, yb, *_ = b.at(plane)
    d = np.hypot(xa - xb, ya - yb)
    d = d[np.isfinite(d)]
    return float(d.max()) if d.size else 0.0


print(f"parity on {args.parity} rays vs CPU float64:")
for p in ("double", "mixed"):
    reg = col.trace(rays, backend="cuda", precision=p, schedule="regroup")
    poo = col.trace(rays, backend="cuda", precision=p, schedule="pool")
    same_as_regroup = bool(all(np.array_equal(getattr(reg, f), getattr(poo, f), equal_nan=True)
                               for f in ("x", "y", "z", "nx", "ny", "nz", "status", "nacc", "nrej"))
                           and np.array_equal(reg._mon, poo._mon, equal_nan=True))
    r = dict(fate_flips=int((ref.status != poo.status).sum()),
             max_spec_m=maxdiff(ref, poo, "specimen"), max_screen_m=maxdiff(ref, poo, "end"),
             bitwise_equal_to_regroup=same_as_regroup)
    out["parity"][p] = r
    print(f"   pool/{p:6s}: fate flips {r['fate_flips']}, max diff {r['max_spec_m']:.2e} m specimen, "
          f"{r['max_screen_m']:.2e} m screen, bit-identical to regroup driver: {same_as_regroup}")

# ---- sweep ------------------------------------------------------------------
rays = mk(args.sweep, 9)
tc = col.trace(rays, backend="cpu").stats["seconds"]
print(f"\nsweep on {args.sweep:,d} rays, mixed precision (CPU float64: {tc:.2f} s, {args.sweep/tc:,.0f} rays/s)")
best = None
for ch, bps in itertools.product(args.chunks, args.bps):
    niter = max(1, 512 // ch)                       # ~512 trial steps per thread per launch
    r = col.trace(rays, backend="cuda", precision="mixed", chunk=ch, blocks_per_sm=bps, niter=niter)
    t = r.stats["seconds"]
    out["sweep"].append(dict(chunk=ch, blocks_per_sm=bps, niter=niter, seconds=t,
                             launches=r.stats["chunks"], threads=r.stats["pool_threads"]))
    print(f"   chunk {ch:3d}  blocks/SM {bps:3d}  ({r.stats['pool_threads']:6d} threads, "
          f"{r.stats['chunks']:4d} launches): {t:6.2f} s  {args.sweep/t:>10,.0f} rays/s  {tc/t:5.2f}x CPU")
    if best is None or t < best[0]:
        best = (t, ch, bps, niter)
_, ch, bps, niter = best
out["best"] = dict(chunk=ch, blocks_per_sm=bps, niter=niter)
print(f"   best: chunk {ch}, blocks/SM {bps}")

# ---- final comparison ---------------------------------------------------------
print("\nfinal comparison:")
for n in args.final:
    rays = mk(n, 9)
    tc = col.trace(rays, backend="cpu").stats["seconds"]
    row = dict(rays=n, cpu_s=tc)
    print(f"   {n:>9,d} rays  CPU float64              : {tc:6.2f} s  {n/tc:>10,.0f} rays/s")
    for label, kw in (("regroup mixed, chunk 8", dict(schedule="regroup", chunk=8)),
                      (f"pool mixed, chunk {ch}", dict(schedule="pool", chunk=ch, blocks_per_sm=bps, niter=niter)),
                      (f"pool double, chunk {ch}", dict(schedule="pool", chunk=ch, blocks_per_sm=bps,
                                                        niter=niter, precision="double"))):
        kw.setdefault("precision", "mixed")
        r = col.trace(rays, backend="cuda", **kw)
        t = r.stats["seconds"]
        row[label] = t
        # kernel time alone, excluding host<->device copies of the ray state
        print(f"   {'':>9s}       GPU {label:22s}: {t:6.2f} s  {n/t:>10,.0f} rays/s  {tc/t:5.2f}x CPU")
    out["final"].append(row)

json.dump(out, open("results/gpu_pool.json", "w"), indent=1)
print("\nwrote results/gpu_pool.json")

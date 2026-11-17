"""Run the column on the GPU, check it against the CPU backend, and time it.

    pip install "numpy<2.3" scipy numba "numba-cuda[cu12]"
    python run_gpu.py                      # parity on 20k rays, timing on 200k and 1M
    python run_gpu.py --parity 2000 --sizes 20000        # quicker

Uses the cached field tables in cache/ (no NGSolve needed) and the excitations
in results/summary.json.  Writes results/gpu_bench.json.
"""
import argparse, json, time
import numpy as np
from numba import cuda

from temray import tem200
from temray.source import make_rays

ap = argparse.ArgumentParser()
ap.add_argument("--parity", type=int, default=20_000)
ap.add_argument("--sizes", type=int, nargs="*", default=[200_000, 1_000_000])
ap.add_argument("--chunks", type=int, nargs="*", default=[64, 128, 256, 512])
args = ap.parse_args()

import os
if not cuda.is_available() and os.environ.get("NUMBA_ENABLE_CUDASIM") != "1":
    raise SystemExit("Numba cannot see a CUDA GPU.  Check the NVIDIA driver and run:  python -m numba -s")
try:
    dev = cuda.get_current_device()
    name = dev.name.decode() if isinstance(dev.name, bytes) else str(dev.name)
    free, total = cuda.current_context().get_memory_info()
    print(f"GPU: {name}, compute capability {dev.compute_capability}, {free/2**30:.1f} of {total/2**30:.1f} GiB free")
except Exception as e:                                   # the simulator has no device info
    name = "simulator"
    print("GPU info unavailable:", e)

S = json.load(open("results/summary.json"))
tabs = tem200.get_tables()
col = tem200.make_column(tabs, z_objective_aperture=S["design"]["z_bfp"])
col.set_excitation(S["excitations"])
alpha_core = 1.25 * S["design"]["alpha_accept"]
out = dict(gpu=name)

# ---- parity -----------------------------------------------------------------
rays = make_rays(args.parity, alpha_max=1.5e-3, alpha_core=alpha_core, core_fraction=0.9, seed=5)
small = {k: v[:256] for k, v in rays.items()}
t0 = time.perf_counter(); col.trace(small, backend="cuda"); t_compile = time.perf_counter() - t0
col.trace(small, backend="cpu")
a = col.trace(rays, backend="cpu")
b = col.trace(rays, backend="cuda")
xa, ya, *_ = a.at("specimen"); xb, yb, *_ = b.at("specimen")
Xa, Ya, *_ = a.at("end"); Xb, Yb, *_ = b.at("end")
fate = int((a.status != b.status).sum())
ds = float(np.nanmax(np.hypot(xa - xb, ya - yb))); de = float(np.nanmax(np.hypot(Xa - Xb, Ya - Yb)))
out["parity"] = dict(rays=args.parity, fate_mismatches=fate, max_diff_specimen_m=ds, max_diff_screen_m=de,
                     gpu_norm_drift=float(b.norm_drift().max()), compile_s=t_compile)
print(f"\nparity on {args.parity} rays (kernel compile {t_compile:.1f} s):")
print(f"   rays with a different fate on GPU vs CPU: {fate}")
print(f"   max position difference: {ds:.2e} m at the specimen, {de:.2e} m at the screen")
print(f"   max | |p|/p0 - 1 | on GPU: {b.norm_drift().max():.1e}")
wa, wb = a.outcomes(rays["w"]), b.outcomes(rays["w"])
for k in wa:
    print(f"   {k:28s} cpu {wa[k]:.6f}   gpu {wb.get(k, 0.0):.6f}")

# ---- timing -----------------------------------------------------------------
out["timing"] = []
print("\nthroughput (float64, tables and particle state resident on the device):")
for n in args.sizes:
    rays = make_rays(n, alpha_max=1.5e-3, alpha_core=alpha_core, core_fraction=0.9, seed=9)
    rc = col.trace(rays, backend="cpu")
    tc = rc.stats["seconds"]
    npush = 3 * (int(rc.nacc.sum()) + int(rc.nrej.sum()))
    print(f"   {n:>9,d} rays  CPU ({rc.stats.get('threads', 'all')} threads): {tc:7.2f} s  {n/tc:>10,.0f} rays/s  {npush/tc/1e6:6.1f} M pushes/s")
    row = dict(rays=n, cpu_s=tc, gpu={})
    for ch in args.chunks:
        try:
            rg = col.trace(rays, backend="cuda", chunk=ch)
        except Exception as e:
            print(f"      chunk {ch}: failed: {type(e).__name__}: {e}")
            continue
        tg = rg.stats["seconds"]
        row["gpu"][ch] = dict(seconds=tg, launches=rg.stats["chunks"])
        print(f"   {'':>9s}       GPU chunk {ch:4d}: {tg:7.2f} s  {n/tg:>10,.0f} rays/s  {npush/tg/1e6:6.1f} M pushes/s"
              f"  ({rg.stats['chunks']} kernel launches, {tc/tg:.1f}x CPU)")
    out["timing"].append(row)

json.dump(out, open("results/gpu_bench.json", "w"), indent=1)
print("\nwrote results/gpu_bench.json")

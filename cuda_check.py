"""CPU vs CUDA backend parity on a small ray set.

With a GPU:      python cuda_check.py results/_cuda_cfg.json 20000
Without a GPU:   NUMBA_ENABLE_CUDASIM=1 python cuda_check.py results/_cuda_cfg.json 24
(the simulator executes the same kernel and chunk/regroup driver in Python)."""
import json, sys
import numpy as np
from temray import tem200
from temray.source import make_rays

cfg = json.load(open(sys.argv[1]))
n = int(sys.argv[2]) if len(sys.argv) > 2 else 24
tabs = tem200.get_tables()
col = tem200.make_column(tabs, z_objective_aperture=cfg["z_bfp"])
col.set_excitation(cfg["ex"])
rays = make_rays(n, alpha_max=1.5e-3, alpha_core=cfg["alpha_core"], core_fraction=0.75, seed=5)
a = col.trace(rays, backend="cpu")
b = col.trace(rays, backend="cuda", chunk=200)
xa, ya, *_ = a.at("end"); xb, yb, *_ = b.at("end")
print(json.dumps(dict(status_equal=bool((a.status == b.status).all()), n_done=int((a.status == 1).sum()),
                      max_diff=float(np.nanmax(np.hypot(xa - xb, ya - yb))), chunks=b.stats["chunks"],
                      steps_equal=bool((a.nacc == b.nacc).all()), cuda_seconds=b.stats["seconds"])))

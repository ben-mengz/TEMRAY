"""Column assembly: field domains, drift gaps, apertures, monitor planes."""
import time
import numpy as np
import numba

from . import kernel as K
from .constants import kinematics


class Column:
    def __init__(self, tables, z_source=0.0, z_end=1.5, tube_radius=10e-3, field_mode="smooth"):
        self.tables = list(tables)
        self.field_mode = field_mode          # "smooth" (C^2 spline of u) or "fe" (raw P2 triangles)
        self.z_source, self.z_end, self.tube_radius = z_source, z_end, tube_radius
        self.apertures = []      # (name, z, radius)
        self.monitors = []       # (name, z)
        self._static = None
        zs = sorted((t.z_lines[0], t.z_lines[-1]) for t in self.tables)
        for (a0, a1), (b0, b1) in zip(zs[:-1], zs[1:]):
            assert a1 <= b0 + 1e-12, "field domains overlap: put those lenses in one circuit"

    def add_aperture(self, name, z, radius):
        self.apertures.append((name, z, radius)); self._static = None

    def set_aperture_radius(self, name, radius):
        self.apertures = [(n, z, radius if n == name else r) for n, z, r in self.apertures]
        self._static = None

    def add_monitor(self, name, z):
        self.monitors.append((name, z)); self._static = None

    # ------------------------------------------------------------------ build
    def _build(self):
        planes = []     # (z, order, type, r2, monitor index, label)
        for d, t in enumerate(self.tables):
            planes.append((t.z_lines[0], 0, K.PL_PASS, np.inf, -1, f"enter {t.name}"))
            planes.append((t.z_lines[-1], 0, K.PL_PASS, np.inf, -1, f"exit {t.name}"))
        for n, z, r in self.apertures:
            planes.append((z, 1, K.PL_APERTURE, r * r, -1, n))
        for m, (n, z) in enumerate(self.monitors):
            planes.append((z, 2, K.PL_PASS, np.inf, m, n))
        planes = [p for p in planes if self.z_source < p[0] <= self.z_end]
        planes.sort(key=lambda p: (p[0], p[1]))
        planes.append((self.z_end, 3, K.PL_END, np.inf, len(self.monitors), "end"))
        self.plane_labels = [p[5] for p in planes]
        self.plane_z = np.array([p[0] for p in planes])
        npl = len(planes)
        pl_type = np.array([p[2] for p in planes], np.int32)
        pl_r2 = np.array([p[3] for p in planes])
        pl_mon = np.array([p[4] for p in planes], np.int32)

        def dom_at(z):
            for d, t in enumerate(self.tables):
                if t.z_lines[0] < z < t.z_lines[-1]:
                    return d
            return -1

        seg_dom = np.full(npl, -1, np.int32)
        seg_r2 = np.full(npl, self.tube_radius**2)
        zprev = self.z_source
        for k in range(npl):
            zk = self.plane_z[k]
            d = dom_at(0.5 * (zprev + zk)) if zk > zprev else -1   # zero-length segment: no-op drift
            seg_dom[k] = d
            if d >= 0:
                seg_r2[k] = self.tables[d].r_track**2
            zprev = zk
        for k in range(npl - 1):           # entering a bore: must fit into it
            if seg_dom[k + 1] >= 0:
                seg_r2[k] = min(seg_r2[k], self.tables[seg_dom[k + 1]].r_track**2)
        self.seg_dom = seg_dom

        nd = len(self.tables)
        smooth = self.field_mode == "smooth"
        dom_f = np.zeros((nd, 5))
        dom_i = np.zeros((nd, 7), np.int64)
        zl, izd, lut = [], [], []
        o_zl = o_lut = o_coef = 0
        self._coef_slices = []
        for d, t in enumerate(self.tables):
            z = t.smooth_z if smooth else t.z_lines
            nr, nzc = (2 * t.nr, len(z) - 1) if smooth else (t.nr, t.nz)
            dz = np.diff(z)
            dl = dz.min()
            nl = int(np.ceil((z[-1] - z[0]) / dl))
            dl = (z[-1] - z[0]) / nl
            l = np.clip(np.searchsorted(z, z[0] + np.arange(nl) * dl, side="right") - 1, 0, nzc - 1)
            dom_f[d] = (z[0], z[0], 1.0 / dl, nr / t.r_track, t.r_track**2)
            dom_i[d] = (nr, nzc, o_zl, o_lut, o_coef, nl, 1 if smooth else 0)
            zl.append(z); izd.append(np.append(1.0 / dz, 0.0)); lut.append(l.astype(np.int32))
            n = nzc * nr * (28 if smooth else 18)
            self._coef_slices.append(slice(o_coef, o_coef + n))
            o_zl += len(z); o_lut += nl; o_coef += n
        self._coef = np.zeros(o_coef)
        self._static = [self.plane_z.copy(), pl_type, pl_r2, pl_mon, seg_dom, seg_r2,
                        dom_f, dom_i, np.concatenate(zl), np.concatenate(izd),
                        np.concatenate(lut), self._coef]
        # a rebuild (monitor/aperture added after set_excitation) must keep the field
        if getattr(self, "excitation", None) is not None:
            self.set_excitation(self.excitation)

    def set_excitation(self, ampere_turns):
        """Linear superposition of the unit-coil solutions; no field re-solve."""
        if self._static is None:
            self._build()
        self.excitation = dict(ampere_turns)
        self._coef_tabs = []
        for t, sl in zip(self.tables, self._coef_slices):
            c = t.coef(ampere_turns, self.field_mode)
            self._coef_tabs.append(c)
            self._coef[sl] = c.ravel()

    def table_bytes(self):
        return sum(a.nbytes for a in self._static[6:])

    def axis_B(self, z):
        z = np.asarray(z, float)
        b = np.zeros_like(z)
        for t, c in zip(self.tables, self._coef_tabs):
            m = (z >= t.z_lines[0]) & (z <= t.z_lines[-1])
            b[m] = t.axis_field(c, z[m])
        return b

    # ------------------------------------------------------------------ trace
    def trace(self, rays, tol_x=1e-9, tol_n=1e-8, hmin=1e-9, hmax=5e-3, h0=2e-4,
              extrapolate=True, land_on_cells=True, backend="cpu", chunk=2, threads=None,
              precision="mixed", schedule="pool", blocks_per_sm=16, niter=256):
        """Trace `rays` (dict with x, y, nx, ny, nz, kq [, z]) through the column.

        precision applies to backend="cuda" only: "mixed" (float32 field and
        rotation arithmetic, float64 state) or "double".  The CPU is always double."""
        if self._static is None:
            self._build()
        n = rays["x"].size
        f8 = lambda a: np.ascontiguousarray(a, dtype=np.float64).copy()
        X, Y = f8(rays["x"]), f8(rays["y"])
        Z = f8(rays["z"]) if "z" in rays else np.full(n, self.z_source)
        NX, NY, NZ, KQ = f8(rays["nx"]), f8(rays["ny"]), f8(rays["nz"]), f8(rays["kq"])
        H, S = np.full(n, h0), np.zeros(n)
        status = np.zeros(n, np.int32)
        ipl = np.searchsorted(self.plane_z, Z, side="right").astype(np.int32)
        nacc, nrej = np.zeros(n, np.int32), np.zeros(n, np.int32)
        mon = np.full((len(self.monitors) + 1, 6, n), np.nan)
        state = [X, Y, Z, NX, NY, NZ, KQ, H, S, status, ipl, nacc, nrej, mon]
        par = np.array([tol_x, tol_n, hmin, hmax, 1.0 if extrapolate else 0.0,
                        1.0 if land_on_cells else 0.0])
        stats = {}
        if threads:
            numba.set_num_threads(threads)
        t0 = time.perf_counter()
        if backend == "cpu":
            K.run_cpu(*state, *self._static, par)
        elif backend == "cuda":
            if self.field_mode != "smooth":
                precision = "double"
            K.run_cuda(state, self._static, par, chunk=chunk, stats=stats, precision=precision,
                       schedule=schedule, blocks_per_sm=blocks_per_sm, niter=niter)
            stats["precision"] = precision
        else:
            raise ValueError(backend)
        stats["seconds"] = time.perf_counter() - t0
        return TraceResult(self, state, stats)


class TraceResult:
    def __init__(self, col, state, stats):
        (self.x, self.y, self.z, self.nx, self.ny, self.nz, self.kq, self.h, self.s,
         self.status, self.ipl, self.nacc, self.nrej, self._mon) = state
        self.col, self.stats = col, stats
        self.names = [n for n, _ in col.monitors] + ["end"]

    def at(self, name):
        """(x, y, nx, ny, nz, s, valid) at a monitor plane."""
        m = self._mon[self.names.index(name)]
        return m[0], m[1], m[2], m[3], m[4], m[5], ~np.isnan(m[0])

    def outcomes(self, w=None):
        """Weighted fate of the rays: fraction stopped at each element."""
        w = np.full(self.x.size, 1.0 / self.x.size) if w is None else w / w.sum()
        out = {}
        for k, lab in enumerate(self.col.plane_labels):
            m = (self.ipl == k) & (self.status == K.APERTURE)
            if m.any():
                out[f"aperture:{lab}"] = float(w[m].sum())
        for code, lab in ((K.WALL, "wall/liner"), (K.TURNED, "turned back"),
                          (K.UNDERFLOW, "step underflow"), (K.DONE, "transmitted")):
            m = self.status == code
            if m.any() or code == K.DONE:
                out[lab] = float(w[m].sum())
        return out

    def norm_drift(self):
        """| |n| - 1 |  == relative momentum-magnitude error (pure B field)."""
        return np.abs(np.sqrt(self.nx**2 + self.ny**2 + self.nz**2) - 1.0)

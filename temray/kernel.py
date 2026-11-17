"""Ray kernel: relativistic Boris pusher with step doubling, exact ballistic
drifts and explicit aperture-plane intersection.

One set of plain-Python physics functions is compiled twice:
  * numba.njit            -> multi-threaded CPU backend (prange over rays)
  * numba.cuda.jit        -> GPU backend (one thread per active ray, chunked)

Equation of motion.  With E = 0 the relativistic Lorentz equation
dp/dt = q v x B, p = gamma m v, keeps |p| and gamma constant, so with ds = v dt
it reads  dn/ds = (q/|p|) n x B  for the unit direction n = p/|p|.  The Boris
rotation with half-angle vector t = (q B dt)/(2 gamma m) = (q/|p|) B ds/2 is
applied to n; this is the standard relativistic Boris push written in path
length (see tests/reference_boris.py for the time-domain cross-check).
Each step is drift(h/2) - rotate(B at midpoint) - drift(h/2): second order,
time-reversible and exactly norm preserving.

Status codes: 0 active, 1 reached final plane, 2 stopped by an aperture,
3 hit the bore/liner wall, 4 turned back (n_z <= 0), 5 step-size underflow.
"""
import math
import numpy as np
import numba
from numba import cuda      # importable without a GPU; kernels compile on first use

ACTIVE, DONE, APERTURE, WALL, TURNED, UNDERFLOW = 0, 1, 2, 3, 4, 5
PL_PASS, PL_APERTURE, PL_END = 0, 1, 2
THIRD = 1.0 / 3.0


def _build(jit, mixed=False):
    """mixed=False: everything in float64 (reference).
    mixed=True: GPU fast path.  State (positions, directions, path length) and
    the step-doubling error estimate stay float64; the expensive arithmetic runs
    in float32 on small, cell-local quantities: the field polynomial (xi, eta in
    [0, 1], float32 coefficients), the Boris rotation *increment* (added to the
    float64 direction), and the step-size power law.  Absolute coordinates are
    never rounded to float32."""
    F = numba.float32 if mixed else numba.float64

    @jit
    def cell_of(d, z, dom_f, dom_i, zl, lut):
        """Index j of the z-cell [zl[j], zl[j+1]) containing z (O(1) via bucket table)."""
        m = int((z - dom_f[d, 1]) * dom_f[d, 2])
        if m < 0:
            m = 0
        elif m > dom_i[d, 5] - 1:
            m = dom_i[d, 5] - 1
        j = lut[dom_i[d, 3] + m]
        o = dom_i[d, 2]
        last = dom_i[d, 1] - 1
        while j < last and z >= zl[o + j + 1]:
            j += 1
        return j

    @jit
    def bfield(d, j, x, y, z, dom_f, dom_i, zl, izd, lut, coef):
        """(inside, Bx, By, Bz) from the per-cell polynomials; j < 0 -> locate the cell."""
        zero = F(0.0)
        r2 = x * x + y * y
        if r2 >= dom_f[d, 4]:
            return False, zero, zero, zero
        fr = math.sqrt(F(r2)) * F(dom_f[d, 3])
        nr = dom_i[d, 0]
        i = int(fr)
        if i > nr - 1:
            i = nr - 1
        xi = fr - F(i)
        if j < 0:
            j = cell_of(d, z, dom_f, dom_i, zl, lut)
        o = dom_i[d, 2]
        eta = F((z - zl[o + j]) * izd[o + j])
        if mixed:
            # smooth field only (checked by the driver)
            b = dom_i[d, 4] + (j * nr + i) * 28
            g = zero
            bz = zero
            for a in range(3, -1, -1):
                ga = coef[b + a * 3] + eta * (coef[b + a * 3 + 1] + eta * coef[b + a * 3 + 2])
                c = b + 12 + a * 4
                za = coef[c] + eta * (coef[c + 1] + eta * (coef[c + 2] + eta * coef[c + 3]))
                g = g * xi + ga
                bz = bz * xi + za
            return True, g * F(x), g * F(y), bz
        if dom_i[d, 6] == 0:
            # raw FE field: quadratic polynomial on the triangle containing the point
            b = dom_i[d, 4] + ((j * nr + i) * 2) * 9
            if eta > xi:
                b += 9
            g = coef[b] + coef[b + 1] * xi + coef[b + 2] * eta
            bz = (coef[b + 3] + xi * (coef[b + 4] + coef[b + 6] * xi + coef[b + 7] * eta)
                  + eta * (coef[b + 5] + coef[b + 8] * eta))
        else:
            # smooth field: bicubic polynomial on the half-cell (Horner in eta, then xi)
            b = dom_i[d, 4] + (j * nr + i) * 28
            g = 0.0
            bz = 0.0
            for a in range(3, -1, -1):
                ga = coef[b + a * 3] + eta * (coef[b + a * 3 + 1] + eta * coef[b + a * 3 + 2])
                c = b + 12 + a * 4
                za = coef[c] + eta * (coef[c + 1] + eta * (coef[c + 2] + eta * coef[c + 3]))
                g = g * xi + ga
                bz = bz * xi + za
        return True, F(g * x), F(g * y), F(bz)

    @jit
    def push(d, j, x, y, z, nx, ny, nz, h, kq, dom_f, dom_i, zl, izd, lut, coef):
        hh = 0.5 * h
        xm = x + nx * hh
        ym = y + ny * hh
        zm = z + nz * hh
        ok, bx, by, bz = bfield(d, j, xm, ym, zm, dom_f, dom_i, zl, izd, lut, coef)
        f = F(kq * hh)
        tx = f * bx
        ty = f * by
        tz = f * bz
        ux = F(nx)
        uy = F(ny)
        uz = F(nz)
        px = ux + (uy * tz - uz * ty)
        py = uy + (uz * tx - ux * tz)
        pz = uz + (ux * ty - uy * tx)
        s = F(2.0) / (F(1.0) + tx * tx + ty * ty + tz * tz)
        # the increment s * (p x t) is O(t); adding it to the float64 direction
        # keeps the rounding error at float32-relative of the increment only
        ax = nx + s * (py * tz - pz * ty)
        ay = ny + s * (pz * tx - px * tz)
        az = nz + s * (px * ty - py * tx)
        return ok, xm + ax * hh, ym + ay * hh, zm + az * hh, ax, ay, az

    @jit
    def advance(i, ntrial, X, Y, Z, NX, NY, NZ, KQ, H, S, status, ipl, nacc, nrej, mon,
                pl_z, pl_type, pl_r2, pl_mon, seg_dom, seg_r2,
                dom_f, dom_i, zl, izd, lut, coef, par):
        tol_x = par[0]
        tol_n = par[1]
        hmin = par[2]
        hmax = par[3]
        extrap = par[4] > 0.5
        land = par[5] > 0.5
        x = X[i]; y = Y[i]; z = Z[i]
        nx = NX[i]; ny = NY[i]; nz = NZ[i]
        kq = KQ[i]; h = H[i]; s = S[i]
        st = status[i]; k = ipl[i]
        na = nacc[i]; nrj = nrej[i]
        trials = 0
        while trials < ntrial and st == ACTIVE:
            trials += 1
            if nz <= 0.0:
                st = TURNED
                break
            zp = pl_z[k]
            d = seg_dom[k]
            arrived = False
            if d < 0:
                # genuinely field-free gap: exact straight line to the next plane
                ds = (zp - z) / nz
                x += nx * ds
                y += ny * ds
                z = zp
                s += ds
                arrived = True
            else:
                # never step across a cell face or an element plane: inside one
                # step the field is a single polynomial in z
                zt = zp
                plane = True
                jc = -1
                if land:
                    jc = cell_of(d, z, dom_f, dom_i, zl, lut)
                    zk = zl[dom_i[d, 2] + jc + 1]
                    if zk < zp:
                        zt = zk
                        plane = False
                sp = (zt - z) / nz              # straight-line path length to the target
                hit = h >= sp
                ht = sp if hit else h
                ok1, x1, y1, z1, a1, b1, c1 = push(d, jc, x, y, z, nx, ny, nz, ht, kq,
                                                   dom_f, dom_i, zl, izd, lut, coef)
                okm, xm, ym, zm, am, bm, cm = push(d, jc, x, y, z, nx, ny, nz, 0.5 * ht, kq,
                                                   dom_f, dom_i, zl, izd, lut, coef)
                ok2, x2, y2, z2, a2, b2, c2 = push(d, jc, xm, ym, zm, am, bm, cm, 0.5 * ht, kq,
                                                   dom_f, dom_i, zl, izd, lut, coef)
                if not (okm and ok2):
                    if ht <= hmin:
                        st = WALL               # the ray really is at the liner radius
                        x = xm; y = ym; z = zm
                    else:
                        h = 0.25 * ht           # approach the wall with smaller steps
                        nrj += 1
                    continue
                ex = max(abs(x2 - x1), abs(y2 - y1), abs(z2 - z1))
                en = max(abs(a2 - a1), abs(b2 - b1), abs(c2 - c1))
                if not ok1:
                    ex = 1e30
                ratio = max(ex / tol_x, en / tol_n) / 3.0
                if ratio <= 1.0 or ht <= hmin:
                    if ratio > 1.0:
                        st = UNDERFLOW
                    if extrap and ratio <= 1.0:
                        # local (Richardson) extrapolation of the symmetric 2nd-order
                        # step -> 4th order; renormalise so |p| is still conserved
                        x = x2 + (x2 - x1) * THIRD
                        y = y2 + (y2 - y1) * THIRD
                        z = z2 + (z2 - z1) * THIRD
                        nx = a2 + (a2 - a1) * THIRD
                        ny = b2 + (b2 - b1) * THIRD
                        nz = c2 + (c2 - c1) * THIRD
                        n2 = nx * nx + ny * ny + nz * nz
                        if mixed:
                            # |n|^2 - 1 is ~1e-8: 2nd-order series avoids a float64 sqrt+div
                            e = n2 - 1.0
                            q = 1.0 - e * (0.5 - 0.375 * e)
                        else:
                            q = 1.0 / math.sqrt(n2)
                        nx *= q; ny *= q; nz *= q
                    else:
                        x = x2; y = y2; z = z2
                        nx = a2; ny = b2; nz = c2
                    s += ht
                    na += 1
                    if ratio > 1e-9:
                        fac = 0.9 * float(F(ratio) ** F(-THIRD))
                        if fac > 4.0:
                            fac = 4.0
                    else:
                        fac = 4.0
                    hn = ht * fac
                    if hit:
                        # land exactly on the plane (residual is O(curvature*h^2))
                        ds = (zt - z) / nz
                        x += nx * ds
                        y += ny * ds
                        z = zt
                        s += ds
                        arrived = plane
                        if hn < h:
                            hn = h
                    h = hn if hn < hmax else hmax
                else:
                    nrj += 1
                    fac = 0.9 * float(F(min(ratio, 1e30)) ** F(-THIRD))
                    if fac < 0.2:
                        fac = 0.2
                    h = ht * fac
            if arrived:
                r2 = x * x + y * y
                if r2 > seg_r2[k]:
                    st = WALL
                elif pl_type[k] == PL_APERTURE and r2 > pl_r2[k]:
                    st = APERTURE
                else:
                    m = pl_mon[k]
                    if m >= 0:
                        mon[m, 0, i] = x
                        mon[m, 1, i] = y
                        mon[m, 2, i] = nx
                        mon[m, 3, i] = ny
                        mon[m, 4, i] = nz
                        mon[m, 5, i] = s
                    if pl_type[k] == PL_END:
                        st = DONE
                    else:
                        k += 1
        X[i] = x; Y[i] = y; Z[i] = z
        NX[i] = nx; NY[i] = ny; NZ[i] = nz
        H[i] = h; S[i] = s
        status[i] = st; ipl[i] = k
        nacc[i] = na; nrej[i] = nrj

    return bfield, push, advance


# ---------------------------------------------------------------- CPU backend
_bfield_cpu, _push_cpu, _advance_cpu = _build(numba.njit(error_model="numpy", inline="always"))


@numba.njit(parallel=True)
def run_cpu(X, Y, Z, NX, NY, NZ, KQ, H, S, status, ipl, nacc, nrej, mon,
            pl_z, pl_type, pl_r2, pl_mon, seg_dom, seg_r2,
            dom_f, dom_i, zl, izd, lut, coef, par):
    for i in numba.prange(X.size):
        _advance_cpu(i, 2_000_000_000, X, Y, Z, NX, NY, NZ, KQ, H, S, status, ipl, nacc, nrej,
                     mon, pl_z, pl_type, pl_r2, pl_mon, seg_dom, seg_r2,
                     dom_f, dom_i, zl, izd, lut, coef, par)


@numba.njit
def bfield_points(d, x, y, z, dom_f, dom_i, zl, izd, lut, coef):
    """Kernel field lookup at many points (for tests)."""
    out = np.empty((x.size, 3))
    for i in range(x.size):
        ok, bx, by, bz = _bfield_cpu(d, -1, x[i], y[i], z[i], dom_f, dom_i, zl, izd, lut, coef)
        out[i, 0] = bx; out[i, 1] = by; out[i, 2] = bz
    return out


# --------------------------------------------------------------- CUDA backend
_cuda_kernels = {}


def _get_cuda_kernel(mixed=False):
    if mixed not in _cuda_kernels:
        adv = _build(cuda.jit(device=True), mixed=mixed)[2]

        @cuda.jit
        def kern(idx, nact, ntrial, X, Y, Z, NX, NY, NZ, KQ, H, S, status, ipl, nacc, nrej,
                 mon, pl_z, pl_type, pl_r2, pl_mon, seg_dom, seg_r2,
                 dom_f, dom_i, zl, izd, lut, coef, par):
            t = cuda.grid(1)
            if t < nact:
                adv(idx[t], ntrial, X, Y, Z, NX, NY, NZ, KQ, H, S, status, ipl, nacc, nrej,
                    mon, pl_z, pl_type, pl_r2, pl_mon, seg_dom, seg_r2,
                    dom_f, dom_i, zl, izd, lut, coef, par)

        @cuda.jit
        def pool(nray, counter, nfin, cur, niter, ntrial, X, Y, Z, NX, NY, NZ, KQ, H, S,
                 status, ipl, nacc, nrej, mon, pl_z, pl_type, pl_r2, pl_mon, seg_dom, seg_r2,
                 dom_f, dom_i, zl, izd, lut, coef, par):
            # persistent threads: each thread owns one ray at a time; every
            # `ntrial` trial steps it checks it, and a finished ray is replaced by
            # the next unstarted one from the global counter.  `cur` carries each
            # thread's ray across launches (-1 = take a new one).
            t = cuda.grid(1)
            if t >= cur.size:
                return
            i = cur[t]
            if i < 0:
                i = cuda.atomic.add(counter, 0, 1)
            it = 0
            while i < nray and it < niter:
                it += 1
                adv(i, ntrial, X, Y, Z, NX, NY, NZ, KQ, H, S, status, ipl, nacc, nrej,
                    mon, pl_z, pl_type, pl_r2, pl_mon, seg_dom, seg_r2,
                    dom_f, dom_i, zl, izd, lut, coef, par)
                if status[i] != ACTIVE:
                    cuda.atomic.add(nfin, 0, 1)
                    i = cuda.atomic.add(counter, 0, 1)
            cur[t] = i
        _cuda_kernels[mixed] = (kern, pool)
    return _cuda_kernels[mixed]


def run_cuda(state, static, par, chunk=2, threads=128, stats=None, precision="mixed",
             schedule="pool", blocks_per_sm=16, niter=256):
    """GPU driver.  Field tables, plane tables and all particle arrays stay on
    the device for the whole run.

    schedule="pool" (default): a fixed pool of persistent threads
        (blocks_per_sm * SMs * threads) pulls rays from a device-side counter;
        a thread whose ray has finished takes a new one after at most `chunk`
        trial steps, so lanes never idle behind long-lived rays and nothing is
        regrouped on the host.  Each launch runs at most `niter` x `chunk` trial
        steps per thread (kept short for the Windows display watchdog); between
        launches only one int32 (finished-ray count) is read back.
    schedule="regroup": the original driver.  After every `chunk` trial steps
        the status / next-plane arrays are read back, finished rays dropped and
        the survivors sorted by segment on the host.

    precision="mixed" (default, see _build) or "double" (all float64).
    """
    if precision not in ("mixed", "double"):
        raise ValueError(precision)
    if schedule not in ("pool", "regroup"):
        raise ValueError(schedule)
    mixed = precision == "mixed"
    if mixed and not (static[7][:, 6] == 1).all():
        raise ValueError('precision="mixed" supports field_mode="smooth" only')
    kern, pool = _get_cuda_kernel(mixed)
    static = list(static)
    if mixed:
        static[11] = static[11].astype(np.float32)        # field coefficients
    d_state = [cuda.to_device(a) for a in state]
    d_static = [cuda.to_device(a) for a in static]
    d_par = cuda.to_device(par)
    n = state[0].size
    nlaunch = 0
    if schedule == "pool":
        sms = cuda.get_current_device().MULTIPROCESSOR_COUNT
        npool = max(1, min(blocks_per_sm * sms, (n + threads - 1) // threads)) * threads
        d_counter = cuda.to_device(np.zeros(1, np.int32))
        d_nfin = cuda.to_device(np.zeros(1, np.int32))
        d_cur = cuda.to_device(np.full(npool, -1, np.int32))
        while True:
            pool[npool // threads, threads](n, d_counter, d_nfin, d_cur, niter, chunk,
                                             *d_state, *d_static, d_par)
            nlaunch += 1
            if int(d_nfin.copy_to_host()[0]) >= n:
                break
        if stats is not None:
            stats["pool_threads"] = npool
    else:
        d_status, d_ipl = d_state[9], d_state[10]
        idx = np.arange(n, dtype=np.int32)
        while idx.size:
            blocks = (idx.size + threads - 1) // threads
            kern[blocks, threads](cuda.to_device(idx), idx.size, chunk, *d_state, *d_static, d_par)
            nlaunch += 1
            st = d_status.copy_to_host()
            act = np.nonzero(st == ACTIVE)[0].astype(np.int32)
            if act.size:
                key = d_ipl.copy_to_host()[act]
                act = act[np.argsort(key, kind="stable")]
            idx = act
    if stats is not None:
        stats["chunks"] = nlaunch
        stats["schedule"] = schedule
    for a, d in zip(state, d_state):
        a[...] = d.copy_to_host()

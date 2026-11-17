"""Axisymmetric magnetostatics with NGSolve and per-element polynomial export.

Formulation
-----------
A_phi = r u(r, z), u in H1 (order 2), u = 0 on the outer box, natural on axis.

    B_r = -dA_phi/dz        = -r u_z
    B_z = (1/r) d(r A_phi)/dr = 2 u + r u_r

Weak form (2*pi dropped, multiplied by mu0):

    int (1/mu_r) [ r^3 u_z v_z + r (2u + r u_r)(2v + r v_r) ] dr dz
        = int mu0 J_phi r^2 v dr dz

u is regular on the axis (u(0, z) = B_z(0, z) / 2), so no 1/r appears anywhere.

Export
------
On straight-sided P2 triangles u is exactly quadratic, hence so are
B_r / r = -u_z (linear) and B_z (quadratic).  For every triangle in the bore
region r < r_track we store 9 numbers in cell-normalised coordinates
(xi, eta) in [0, 1]^2:

    B_r / r = g0 + g1 xi + g2 eta
    B_z     = b0 + b1 xi + b2 eta + b3 xi^2 + b4 xi eta + b5 eta^2

which is the finite-element field itself, not an interpolation of it ("fe" mode).
Cartesian components follow algebraically:  B_x = x (B_r/r),  B_y = y (B_r/r).

The FE field is only C^0 in u, so B jumps by O(h^2) across element edges and a
trajectory integrator converges at first order through those jumps.  The
default tracking tables ("smooth" mode) therefore use the P2 *nodal values* of
u, which lie on a tensor grid of half the cell size, and build the C^2
tensor-product cubic spline through them (u_r = 0 on the axis).  Its exact
derivatives give, per half-cell, polynomial coefficients

    B_r / r = sum_{a<4, b<3} G_ab xi^a eta^b,    B_z = sum_{a<4, b<4} Z_ab xi^a eta^b

that are continuous with continuous first derivatives everywhere, and still
exactly divergence-free because they derive from A_phi = r u.
"""
from dataclasses import dataclass
import time
import numpy as np

from .constants import MU0
from .geometry import Circuit, build_grid


# P2 nodes of the two triangles of the unit cell (diagonal (0,0)-(1,1)):
#   tri 0: (0,0) (1,0) (1,1)   [eta <= xi]      tri 1: (0,0) (1,1) (0,1)   [eta > xi]
# reference nodes used with MapToAllElements: 3 vertices + 3 edge midpoints
_REF = [(1, 0), (0, 1), (0, 0), (0.5, 0.5), (0, 0.5), (0.5, 0)]


def _vander(xi, eta):
    return np.stack([np.ones_like(xi), xi, eta, xi * xi, xi * eta, eta * eta], axis=-1)


@dataclass
class FieldTable:
    """Unit-excitation polynomial field tables of one circuit (bore region only)."""
    name: str
    coil_names: list
    z_lines: np.ndarray          # (nz+1,)
    dr: float                    # uniform radial cell size, r_lines = i*dr
    nr: int
    coef_unit: np.ndarray        # (ncoil, nz, nr, 2, 9)  [T per ampere-turn]  "fe" mode
    info: dict
    smooth_unit: np.ndarray = None   # (ncoil, len(smooth_z)-1, 2nr, 28)       "smooth" mode
    smooth_z: np.ndarray = None      # z knots of the smooth table

    @property
    def nz(self):
        return len(self.z_lines) - 1

    @property
    def r_track(self):
        return self.nr * self.dr

    def coef(self, ampere_turns, mode="fe"):
        """Combined table for the given excitations {coil_name: NI}."""
        w = np.array([ampere_turns[n] for n in self.coil_names], float)
        return np.tensordot(w, self.coef_unit if mode == "fe" else self.smooth_unit, axes=1)

    def eval_smooth(self, coef, r, z):
        r = np.asarray(r, float)
        z = np.asarray(z, float)
        zh = self.smooth_z
        fr = r / (0.5 * self.dr)
        i = np.minimum(fr.astype(np.int64), 2 * self.nr - 1)
        xi = fr - i
        j = np.clip(np.searchsorted(zh, z, side="right") - 1, 0, len(zh) - 2)
        eta = (z - zh[j]) / (zh[j + 1] - zh[j])
        c = coef[j, i]
        xp = np.stack([np.ones_like(xi), xi, xi**2, xi**3], -1)
        ep = np.stack([np.ones_like(eta), eta, eta**2, eta**3], -1)
        g = np.einsum("...ab,...a,...b->...", c[..., :12].reshape(c.shape[:-1] + (4, 3)), xp, ep[..., :3])
        bz = np.einsum("...ab,...a,...b->...", c[..., 12:].reshape(c.shape[:-1] + (4, 4)), xp, ep)
        return g * r, bz

    # numpy reference evaluation (same arithmetic as the tracking kernel) --------
    def eval(self, coef, r, z):
        r = np.asarray(r, float)
        z = np.asarray(z, float)
        fr = r / self.dr
        i = np.minimum(fr.astype(np.int64), self.nr - 1)
        xi = fr - i
        j = np.clip(np.searchsorted(self.z_lines, z, side="right") - 1, 0, self.nz - 1)
        eta = (z - self.z_lines[j]) / (self.z_lines[j + 1] - self.z_lines[j])
        t = (eta > xi).astype(np.int64)
        c = coef[j, i, t]
        g = c[..., 0] + c[..., 1] * xi + c[..., 2] * eta
        bz = (c[..., 3] + c[..., 4] * xi + c[..., 5] * eta + c[..., 6] * xi * xi
              + c[..., 7] * xi * eta + c[..., 8] * eta * eta)
        return g * r, bz

    def axis_field(self, coef, z):
        f = self.eval if coef.ndim == 4 else self.eval_smooth
        return f(coef, np.zeros_like(z), z)[1]


_HERM = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [-3, 3, -2, -1], [2, -2, 1, 1]], float)


def smooth_table(U, r_nodes, z_nodes):
    """C^2 bicubic spline through nodal u on the half grid -> (2nz, 2nr, 28) B polynomials.

    U[jz, ir] = u(r_nodes[ir], z_nodes[jz]); r_nodes uniform starting at r = 0.
    """
    from scipy.interpolate import CubicSpline
    bc_r = ((1, np.zeros(U.shape[0])), "not-a-knot")  # u is even in r
    Ur = CubicSpline(r_nodes, U, axis=1, bc_type=bc_r)(r_nodes, 1)
    Uz = CubicSpline(z_nodes, U, axis=0, bc_type="not-a-knot")(z_nodes, 1)
    Urz = CubicSpline(r_nodes, Uz, axis=1, bc_type=bc_r)(r_nodes, 1)
    hr = np.diff(r_nodes)[None, :]
    hz = np.diff(z_nodes)[:, None]

    def corners(A, sr=1.0, sz=1.0):                   # (nz, nr, 2[xi], 2[eta])
        A = A * sr * sz
        return np.stack([np.stack([A[:-1, :-1], A[1:, :-1]], -1),
                         np.stack([A[:-1, 1:], A[1:, 1:]], -1)], -2)

    nzc, nrc = len(z_nodes) - 1, len(r_nodes) - 1
    F = np.empty((nzc, nrc, 4, 4))
    f, fx, fy, fxy = corners(U), corners(Ur), corners(Uz), corners(Urz)
    hx = hr[:, :, None, None]
    hy = hz[:, :, None, None]
    F[..., :2, :2] = f
    F[..., 2:, :2] = fx * hx
    F[..., :2, 2:] = fy * hy
    F[..., 2:, 2:] = fxy * hx * hy
    c = np.einsum("ap,...pq,bq->...ab", _HERM, F, _HERM)      # u = sum c_ab xi^a eta^b
    G = np.empty((nzc, nrc, 4, 3))
    Z = np.empty((nzc, nrc, 4, 4))
    for b in range(3):
        G[..., b] = -(b + 1) * c[..., b + 1] / hz[:, :, None]
    ii = np.arange(nrc)[None, :, None]
    for a in range(4):
        Z[..., a, :] = (2 + a) * c[..., a, :]
        if a < 3:
            Z[..., a, :] += ii * (a + 1) * c[..., a + 1, :]
    return np.concatenate([G.reshape(nzc, nrc, 12), Z.reshape(nzc, nrc, 16)], axis=-1)


def make_mesh(c: Circuit):
    """Structured triangular NGSolve mesh; returns (mesh, r_lines, z_lines, mat)."""
    import ngsolve
    from netgen.meshing import Mesh as NGMesh, MeshPoint, Pnt, Element2D, Element1D

    rl, zl, mat = build_grid(c)
    nr, nz = len(rl) - 1, len(zl) - 1
    ng = NGMesh(dim=2)
    pid = [[ng.Add(MeshPoint(Pnt(float(r), float(z), 0.0))) for r in rl] for z in zl]

    names = ["air", "iron"] + [f"coil{k}" for k in range(len(c.coil_names))]
    reg = [ng.AddRegion(n, dim=2) for n in names]
    for j in range(nz):
        row, p0, p1 = mat[j], pid[j], pid[j + 1]
        for i in range(nr):
            d = reg[row[i]]
            ng.Add(Element2D(d, [p0[i], p0[i + 1], p1[i + 1]]))     # tri 0
            ng.Add(Element2D(d, [p0[i], p1[i + 1], p1[i]]))         # tri 1
    b_axis = ng.AddRegion("axis", dim=1)
    b_out = ng.AddRegion("outer", dim=1)
    for j in range(nz):
        ng.Add(Element1D([pid[j + 1][0], pid[j][0]], index=b_axis))
        ng.Add(Element1D([pid[j][nr], pid[j + 1][nr]], index=b_out))
    for i in range(nr):
        ng.Add(Element1D([pid[0][i], pid[0][i + 1]], index=b_out))
        ng.Add(Element1D([pid[nz][i + 1], pid[nz][i]], index=b_out))
    return ngsolve.Mesh(ng), rl, zl, mat


def solve_circuit(c: Circuit, tol=1e-12, verbose=True, return_fe=False, z_stride=2):
    """One combined solve of circuit `c`: a unit-excitation solution per coil.

    z_stride: the smooth tracking table uses every z_stride-th node plane of the
    P2 half grid as spline knots (1 = all nodes, 2 = element vertices, ...).  The
    tracer takes at least one step per table cell, so this trades table
    resolution against speed independently of the FE mesh."""
    import ngsolve as ngs
    from ngsolve.krylovspace import CGSolver

    t0 = time.perf_counter()
    mesh, rl, zl, mat = make_mesh(c)
    nr, nz, nrt = len(rl) - 1, len(zl) - 1, c.nr_track
    t_mesh = time.perf_counter() - t0

    fes = ngs.H1(mesh, order=2, dirichlet="outer")
    u, v = fes.TnT()
    r = ngs.x
    nu = mesh.MaterialCF({"iron": 1.0 / c.mur}, default=1.0)
    a = ngs.BilinearForm(fes, symmetric=True)
    a += nu * (r**3 * ngs.grad(u)[1] * ngs.grad(v)[1]
               + r * (2 * u + r * ngs.grad(u)[0]) * (2 * v + r * ngs.grad(v)[0])) * ngs.dx
    pre = ngs.Preconditioner(a, "bddc")
    a.Assemble()

    # element nodes, in the order elements were added (2 per cell, row-major)
    ir = ngs.IntegrationRule(_REF, [0.0] * 6)
    pts = mesh.MapToAllElements(ir, ngs.VOL)
    xy = ngs.CoefficientFunction((ngs.x, ngs.y))(pts).reshape(nz, nr, 2, 6, 2)
    r0 = rl[:-1][None, :, None, None]
    z0 = zl[:-1][:, None, None, None]
    xi = (xy[..., 0] - r0) / np.diff(rl)[None, :, None, None]
    eta = (xy[..., 1] - z0) / np.diff(zl)[:, None, None, None]
    assert xi.min() > -1e-9 and xi.max() < 1 + 1e-9 and eta.min() > -1e-9 and eta.max() < 1 + 1e-9, \
        "element ordering is not the structured ordering"
    assert np.abs(xi - xi[0, 0]).max() < 1e-7 and np.abs(eta - eta[0, 0]).max() < 1e-7
    # nodal -> monomial maps (identical for every cell in normalised coordinates)
    Vinv = [np.linalg.inv(_vander(xi[0, 0, t], eta[0, 0, t])) for t in (0, 1)]

    dz = np.diff(zl)[:, None, None]
    ii = np.arange(nrt)[None, :, None]
    ncoil = len(c.coil_names)
    coef_unit = np.empty((ncoil, nz, nrt, 2, 9))
    ks = np.unique(np.append(np.arange(0, 2 * nz + 1, z_stride), 2 * nz))
    smooth_unit = np.empty((ncoil, len(ks) - 1, 2 * nrt, 28))
    off = [[(int(round(2 * xi[0, 0, t, n])), int(round(2 * eta[0, 0, t, n]))) for n in range(6)]
           for t in (0, 1)]
    zh = np.empty(2 * nz + 1)
    zh[0::2] = zl
    zh[1::2] = 0.5 * (zl[1:] + zl[:-1])
    rh = np.arange(2 * nrt + 1) * (c.r_track / (2 * nrt))
    iters, bmax_iron, bq_iron, fes_out = [], [], [], []
    inv = CGSolver(a.mat, pre.mat, tol=tol, maxiter=5000)
    for k in range(ncoil):
        area = sum((R.r1 - R.r0) * (R.z1 - R.z0) for R in c.rects if R.coil == k)
        f = ngs.LinearForm(fes)
        f += (MU0 / area) * r**2 * v * ngs.dx(definedon=mesh.Materials(f"coil{k}"))
        f.Assemble()
        gfu = ngs.GridFunction(fes)
        gfu.vec.data = inv * f.vec
        iters.append(inv.iterations)

        un = gfu(pts).reshape(nz, nr, 2, 6)[:, :nrt]                  # bore region
        cm = np.stack([un[:, :, t] @ Vinv[t].T for t in (0, 1)], axis=2)   # (nz,nrt,2,6)
        c0, c1, c2, c3, c4, c5 = (cm[..., m] for m in range(6))
        out = coef_unit[k]
        out[..., 0] = -c2 / dz
        out[..., 1] = -c4 / dz
        out[..., 2] = -2 * c5 / dz
        out[..., 3] = 2 * c0 + ii * c1
        out[..., 4] = 3 * c1 + 2 * ii * c3
        out[..., 5] = 2 * c2 + ii * c4
        out[..., 6] = 4 * c3
        out[..., 7] = 3 * c4
        out[..., 8] = 2 * c5

        U = np.empty((2 * nz + 1, 2 * nrt + 1))                       # nodal u on the half grid
        for t in (0, 1):
            for n, (a_, b_) in enumerate(off[t]):
                U[b_:b_ + 2 * nz:2, a_:a_ + 2 * nrt:2] = un[:, :, t, n]
        smooth_unit[k] = smooth_table(U[ks], rh, zh[ks])

        Br = -r * ngs.grad(gfu)[1]
        Bz = 2 * gfu + r * ngs.grad(gfu)[0]
        if "iron" in [m for m in mesh.GetMaterials()] and (mat == 1).any():
            cen = mesh.MapToAllElements(ngs.IntegrationRule([(1 / 3, 1 / 3)], [0.5]), ngs.VOL)
            bb = np.hypot(Br(cen), Bz(cen)).reshape(nz, nr, 2)
            bi = bb[mat == 1].ravel()
            wa = np.repeat((np.diff(zl)[:, None] * np.diff(rl)[None, :])[mat == 1], 2)
            o = np.argsort(bi)
            cw = np.cumsum(wa[o]) / wa.sum()
            bmax_iron.append(float(bi.max()))
            bq_iron.append(float(bi[o][np.searchsorted(cw, 0.99)]))
        else:
            bmax_iron.append(0.0)
            bq_iron.append(0.0)
        if return_fe:
            fes_out.append((mesh, gfu, Br, Bz))

    info = dict(ndof=fes.ndof, nel=2 * nr * nz, nr=nr, nz=nz, cg_iters=iters,
                bmax_iron_per_At=bmax_iron, bq99_iron_per_At=bq_iron, t_mesh=t_mesh,
                t_total=time.perf_counter() - t0, mur=c.mur,
                z_stride=z_stride)
    tab = FieldTable(c.name, list(c.coil_names), zl.copy(), c.r_track / nrt, nrt, coef_unit, info,
                     smooth_unit, zh[ks].copy())
    if verbose:
        print(f"[{c.name}] {info['nel']} P2 triangles, {info['ndof']} dofs, "
              f"CG+BDDC iterations {iters}, {info['t_total']:.1f} s")
    return (tab, fes_out) if return_fe else tab

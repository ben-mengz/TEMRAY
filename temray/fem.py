"""Axisymmetric magnetostatics on an unstructured mesh for arbitrary polygonal
iron and coil cross-sections, exported as the tracker's smooth field table.

Same formulation as ``temray.fields`` (A_phi = r u, P2 H1, u = 0 on the outer
box, natural condition on the axis, linear iron, one unit-ampere-turn solve per
coil).  Differences:

* geometry: any simple polygons (``temray.lens.LensParams.polygons()`` or
  hand-made), meshed by Netgen/OCC, so conical pole pieces are exact instead
  of staircases;
* export: u is sampled on the tensor half-grid of the bore region (uniform in
  r, graded in z) and the C2 spline table is built from those samples with
  ``fields.smooth_table`` -- exactly the table format the kernel reads.  Only
  ``field_mode="smooth"`` is available (the raw "fe" table needs the
  structured mesh of ``fields.py``).

Main entry points: ``solve_polygons`` (generic) and ``solve_lens`` (a
``LensParams`` template, cached on disk).
"""
import hashlib
import os
import time
import numpy as np

from .constants import MU0
from .fields import FieldTable, smooth_table


def _signed_area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


def _face(P):
    from netgen.occ import WorkPlane
    P = np.asarray(P, float)
    if _signed_area(P) < 0:              # OCC drops clockwise faces in booleans
        P = P[::-1]
    wp = WorkPlane()
    wp.MoveTo(float(P[0, 0]), float(P[0, 1]))
    for x, y in P[1:]:
        wp.LineTo(float(x), float(y))
    wp.Close()
    return wp.Face()


def _knots(z0, z1, zf0, zf1, hmin, hmax, grow):
    """Graded knot positions on [z0, z1], spacing hmin inside [zf0, zf1]."""
    def h(z):
        d = max(zf0 - z, z - zf1, 0.0)
        return min(hmin + grow * d, hmax)
    pts = [z0]
    while pts[-1] < z1 - 1e-15:
        pts.append(pts[-1] + h(pts[-1]))
    pts = np.asarray(pts)
    if len(pts) > 2 and (z1 - pts[-2]) < 0.35 * (pts[-1] - pts[-2]):
        pts = np.delete(pts, -2)
    return z0 + (pts - z0) * (z1 - z0) / (pts[-1] - z0)


def solve_polygons(name, iron, coils, z_c, z_range, r_max, r_track, mur=4000.0,
                   h_max=5e-3, h_bore=None, h_fine=None, fine_zone=None, fine_lines=(),
                   h_axis=None, axis_width=None,
                   nr=32, knot_min=None, knot_max=2e-3, knot_grow=0.12,
                   grading=0.25, tol=1e-12, verbose=True, return_fe=False):
    """Solve one magnetic circuit given as polygons and return a FieldTable.

    iron        list of (n, 2) arrays (r, z), z relative to z_c
    coils       {coil_name: (n, 2) array}; each solved for 1 ampere-turn
    z_c         absolute z of the local origin [m]
    z_range     absolute (z_min, z_max) of the solve box = field-table extent
    r_max       outer radius of the solve box
    r_track     tracking radius; the field table covers 0 <= r <= r_track
    h_bore      mesh size in the bore strip r < r_track (default r_track/8)
    h_axis, axis_width   finer mesh in the strip r < axis_width along the whole axis
                (default: none).  Needed for the aberrations of thin beams: P2
                elements much larger than the beam do not resolve the r^2
                structure of the field near the axis (third-order aberrations),
                although focusing is unaffected.
    h_fine, fine_zone=(r1, z0, z1) (relative z)   mesh size in that rectangle
    fine_lines  polylines (relative z) along which the mesh is h_fine (pole surfaces)
    nr          radial cells of the field table (half-grid has 2 nr)
    knot_min/max/grow   z-knot spacing of the table (min inside fine_zone)
    """
    import ngsolve as ngs
    from netgen.occ import Glue, OCCGeometry, X
    from netgen.meshing import MeshingParameters
    from ngsolve.krylovspace import CGSolver

    t0 = time.perf_counter()
    za, zb = z_range[0] - z_c, z_range[1] - z_c
    h_bore = h_bore or r_track / 8
    h_fine = h_fine or h_bore / 2
    knot_min = knot_min or h_fine

    box = _face(np.array([(0, za), (r_max, za), (r_max, zb), (0, zb)]))
    box.edges.name = "outer"
    box.edges.Min(X).name = "axis"
    fe_iron = [_face(P) for P in iron]
    fe_coil = {k: _face(P) for k, P in coils.items()}
    air = box
    for f in fe_iron + list(fe_coil.values()):
        air = air - f
    air.faces.name = "air"
    parts = [air]
    for f in fe_iron:
        f.faces.name = "iron"
        parts.append(f)
    coil_names = list(coils)
    for k, n in enumerate(coil_names):
        fe_coil[n].faces.name = f"coil{k}"
        parts.append(fe_coil[n])
    shape = Glue(parts)

    mp = MeshingParameters(maxh=h_max, grading=grading)
    for z in np.arange(za, zb + h_bore, h_bore):                    # bore strip
        for r in np.linspace(0, r_track, max(2, int(np.ceil(r_track / h_bore)) + 1)):
            mp.RestrictH(x=float(r), y=float(z), z=0.0, h=h_bore)
    if h_axis and axis_width:                                        # axis strip
        for z in np.arange(za, zb + h_axis, h_axis):
            for r in np.arange(0, axis_width + h_axis, h_axis):
                mp.RestrictH(x=float(r), y=float(z), z=0.0, h=h_axis)
    if fine_zone is not None:
        r1, z0, z1 = fine_zone
        for z in np.arange(z0, z1 + h_fine, h_fine):
            for r in np.arange(0, r1 + h_fine, h_fine):
                mp.RestrictH(x=float(r), y=float(z), z=0.0, h=h_fine)
    for line in fine_lines:
        line = np.asarray(line, float)
        for a, b in zip(line[:-1], line[1:]):
            n = max(2, int(np.ceil(np.hypot(*(b - a)) / h_fine)) + 1)
            for t in np.linspace(0, 1, n):
                p = a + t * (b - a)
                mp.RestrictH(x=float(p[0]), y=float(p[1]), z=0.0, h=h_fine)
    mesh = ngs.Mesh(OCCGeometry(shape, dim=2).GenerateMesh(mp=mp))
    mats = mesh.GetMaterials()
    if "iron" not in mats and len(iron):
        raise RuntimeError("iron region lost in meshing (self-intersecting polygon?)")
    t_mesh = time.perf_counter() - t0

    fes = ngs.H1(mesh, order=2, dirichlet="outer")
    u, v = fes.TnT()
    r = ngs.x
    nu = mesh.MaterialCF({"iron": 1.0 / mur}, default=1.0)
    a = ngs.BilinearForm(fes, symmetric=True)
    a += nu * (r**3 * ngs.grad(u)[1] * ngs.grad(v)[1]
               + r * (2 * u + r * ngs.grad(u)[0]) * (2 * v + r * ngs.grad(v)[0])) * ngs.dx
    pre = ngs.Preconditioner(a, "bddc")
    a.Assemble()
    inv = CGSolver(a.mat, pre.mat, tol=tol, maxiter=10000)

    # sampling grid of the table: half grid in r, graded knots in z
    rh = np.arange(2 * nr + 1) * (r_track / (2 * nr))
    if fine_zone is not None:
        zf0, zf1 = fine_zone[1], fine_zone[2]
    else:
        zf0 = zf1 = 0.0
    zk = _knots(za, zb, zf0, zf1, knot_min, knot_max, knot_grow)
    RR, ZZ = np.meshgrid(rh, zk)
    sample = mesh(RR.ravel(), ZZ.ravel())

    # iron |B| statistics at element centroids
    cen = mesh.MapToAllElements(ngs.IntegrationRule([(1 / 3, 1 / 3)], [0.5]), ngs.VOL)
    is_iron = mesh.MaterialCF({"iron": 1.0}, default=0.0)(cen).ravel() > 0.5
    area = ngs.Integrate(ngs.CF(1.0), mesh, element_wise=True).NumPy()

    smooth_unit = np.empty((len(coil_names), len(zk) - 1, 2 * nr, 28))
    iters, bmax_iron, bq_iron, fe_out = [], [], [], []
    for k, n in enumerate(coil_names):
        A = ngs.Integrate(ngs.CF(1.0), mesh, definedon=mesh.Materials(f"coil{k}"))
        f = ngs.LinearForm(fes)
        f += (MU0 / A) * r**2 * v * ngs.dx(definedon=mesh.Materials(f"coil{k}"))
        f.Assemble()
        gfu = ngs.GridFunction(fes)
        gfu.vec.data = inv * f.vec
        iters.append(inv.iterations)
        U = gfu(sample).reshape(len(zk), len(rh))
        smooth_unit[k] = smooth_table(U, rh, zk + z_c)
        Br = -r * ngs.grad(gfu)[1]
        Bz = 2 * gfu + r * ngs.grad(gfu)[0]
        if is_iron.any():
            bb = np.hypot(Br(cen), Bz(cen)).ravel()[is_iron]
            wa = area[is_iron]
            o = np.argsort(bb)
            cw = np.cumsum(wa[o]) / wa.sum()
            bmax_iron.append(float(bb.max()))
            bq_iron.append(float(bb[o][np.searchsorted(cw, 0.99)]))
        else:
            bmax_iron.append(0.0)
            bq_iron.append(0.0)
        if return_fe:
            fe_out.append((mesh, gfu, Br, Bz))

    info = dict(ndof=fes.ndof, nel=mesh.ne, cg_iters=iters, bmax_iron_per_At=bmax_iron,
                bq99_iron_per_At=bq_iron, t_mesh=t_mesh, t_total=time.perf_counter() - t0,
                mur=mur, mesher="netgen-occ", h_bore=h_bore, h_fine=h_fine, nknots=len(zk))
    zabs = zk + z_c
    tab = FieldTable(name, coil_names, np.array([zabs[0], zabs[-1]]), r_track / nr, nr, None, info,
                     smooth_unit, zabs.copy())
    if verbose:
        print(f"[{name}] {mesh.ne} P2 triangles (unstructured), {fes.ndof} dofs, "
              f"CG+BDDC iterations {iters}, {info['t_total']:.1f} s")
    return (tab, fe_out) if return_fe else tab


# --------------------------------------------------------------------------
# lens template
# --------------------------------------------------------------------------
def mesh_settings(p, refine=2.0):
    """Default mesh/table resolution for a LensParams `p` (refine 2 ~ tem200 default)."""
    gap = min(p.up.gap + p.dn.gap, 2 * p.r_min)
    h_fine = gap / (10 * refine)
    r_face = max(p.up.r_face, p.dn.r_face)
    # axis strip: thin beams (radius << h_bore) need small elements next to the axis for
    # their aberrations (slide lens, Cs from a <= 3 mrad rays at refine 2: 385 mm without,
    # 422 mm with the strip = the wide-beam / converged value); focusing is unaffected
    return dict(h_max=2 * min(5e-3, 0.1 * p.r_out) / refine,
                h_bore=p.rt / (4 * refine), h_fine=h_fine,
                h_axis=max(p.rt / (32 * refine), p.rt / 96), axis_width=p.rt / 24,   # floor: Netgen fails on ~10 um strips
                fine_zone=(1.3 * r_face, -1.5 * p.up.gap - p.bore("up"), 1.5 * p.dn.gap + p.bore("dn")),
                nr=int(round(16 * refine)), knot_min=h_fine, knot_max=4e-3 / refine)


def solve_lens(p, refine=2.0, cache_dir="cache", verbose=True, return_fe=False, **over):
    """Field table of a LensParams lens for 1 ampere-turn (cached on disk).

    Usage::

        tab = solve_lens(params)                          # FieldTable
        coef = tab.coef({params.name: NI}, "smooth")     # any excitation, no re-solve
        Br, Bz = tab.eval_smooth(coef, r, z)             # field anywhere in the bore
        col = Column([tab, ...]); col.set_excitation({params.name: NI}); col.trace(rays)
    """
    polys = p.polygons()
    ms = mesh_settings(p, refine)
    ms.update(over)
    lines = []
    for side, pole, nm in ((-1, p.up, "up"), (1, p.dn, "dn")):
        pts = [(p.bore(nm), side * pole.gap), (pole.r_face, side * pole.gap)]
        pts += [(r, side * d) for r, d in pole.flank]
        lines.append(np.array(pts))
    za, zb = p.z_range
    args = dict(name=p.name, iron=polys["iron"], coils=polys["coil"], z_c=p.z_c, z_range=(za, zb),
                r_max=p.r_out + p.margin_r, r_track=p.rt, mur=p.mur, fine_lines=lines, **ms)
    if return_fe:
        return solve_polygons(verbose=verbose, return_fe=True, **args)
    key = hashlib.sha1((p.key() + repr(sorted(ms.items()))).encode()).hexdigest()[:16]
    path = os.path.join(cache_dir, f"lens_{p.name}_{key}.npz") if cache_dir else None
    if path and os.path.exists(path):
        return load_table(path)
    tab = solve_polygons(verbose=verbose, **args)
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        save_table(tab, path)
    return tab


def save_table(t, path):
    np.savez_compressed(path, name=t.name, coils=np.array(t.coil_names), z=t.z_lines,
                        smooth=t.smooth_unit, smooth_z=t.smooth_z, meta=np.array([t.dr, t.nr]),
                        info=np.array(repr(t.info)))


def load_table(path):
    f = np.load(path)
    dr, nr = f["meta"]
    return FieldTable(str(f["name"]), [str(s) for s in f["coils"]], f["z"], float(dr), int(nr), None,
                      eval(str(f["info"])), f["smooth"], f["smooth_z"])

"""Choose lens excitations for the 200 kV column (paraxial design + full-tracer trim)."""
import numpy as np
from scipy.optimize import brentq

from .paraxial import transfer
from . import tem200 as T


def _first_root(f, lo, hi, n=60):
    xs = np.linspace(lo, hi, n)
    fs = [f(x) for x in xs]
    for a, b, fa, fb in zip(xs[:-1], xs[1:], fs[:-1], fs[1:]):
        if fa * fb < 0:
            return brentq(f, a, b, xtol=1e-9)
    raise RuntimeError("no root in bracket")


def design(col, kq, target_radius=0.5 * np.sqrt(4e-12 / np.pi), base=None, c2_aperture_z=0.340,
           c2_aperture_r=50e-6, verbose=True):
    """Paraxial design:
      OBJ   images the specimen onto the SA plane,
      INT2  makes the specimen conjugate to the screen,
      C2    (over-focused) spreads the beam to `target_radius` at the specimen.
    Returns (excitations, info)."""
    ex = dict(C1=1400.0, C2=1700.0, OBJ=4000.0, INT1=1700.0, INT2=1500.0, PROJ=4000.0)
    if base:
        ex.update(base)

    def m(za, zb, **kw):
        col.set_excitation({**ex, **kw})
        return transfer(col, za, zb, kq)[0]

    ex["OBJ"] = _first_root(lambda v: m(T.Z_SPECIMEN, T.Z_SA, OBJ=v)[0, 1], 2500, 5500)
    z_bfp = brentq(lambda z: m(T.Z_SPECIMEN, z)[0, 0], T.Z_OBJ, T.Z_OBJ + 0.03, xtol=1e-7)
    ex["INT2"] = _first_root(lambda v: m(T.Z_SPECIMEN, T.Z_SCREEN, INT2=v)[0, 1], 600, 3000)

    def radius(v):       # illuminated radius for an on-axis source point, signed
        b_ap = m(0.0, c2_aperture_z, C2=v)[0, 1]
        b_sp = m(0.0, T.Z_SPECIMEN, C2=v)[0, 1]
        return b_sp * c2_aperture_r / b_ap

    c2_focus = _first_root(radius, 600, 3000)
    # over-focus: crossover above the specimen -> stronger C2 than the focus value
    f = lambda v: abs(radius(v)) - target_radius
    ex["C2"] = _first_root(f, c2_focus, c2_focus * 1.5, n=200)
    col.set_excitation(ex)
    Msc, th = transfer(col, T.Z_SPECIMEN, T.Z_SCREEN, kq)
    info = dict(alpha_accept=abs(c2_aperture_r / m(0.0, c2_aperture_z)[0, 1]), c2_focus=c2_focus, z_bfp=z_bfp, magnification=Msc[0, 0], image_rotation_deg=np.degrees(th),
                M_objective=m(T.Z_SPECIMEN, T.Z_SA)[0, 0])
    col.set_excitation(ex)
    if verbose:
        print("excitations [A-turns]:", {k: round(v, 3) for k, v in ex.items()})
        print(f"C2 focus value {c2_focus:.2f} A-t; objective M = {info['M_objective']:.2f}; "
              f"specimen->screen M = {info['magnification']:.1f}, "
              f"rotation {info['image_rotation_deg']:.1f} deg; back focal plane z = {z_bfp:.5f}")
    return ex, info


def trim_c2(col, ex, rays, target_area=1e-12, tol=2e-3, trace_kw=None, verbose=True):
    """Secant iteration on C2 with the full tracer so that the rms-equivalent
    illuminated area 2*pi*r_rms^2 at the specimen equals `target_area`."""
    trace_kw = trace_kw or {}
    w = rays["w"]

    def area(v):
        col.set_excitation({**ex, "C2": v})
        x, y, *_, ok = col.trace(rays, **trace_kw).at("specimen")
        ww = w[ok] / w[ok].sum()
        cx, cy = (ww * x[ok]).sum(), (ww * y[ok]).sum()
        return 2 * np.pi * (ww * ((x[ok] - cx) ** 2 + (y[ok] - cy) ** 2)).sum()

    v0, v1 = ex["C2"], ex["C2"] * 1.002
    a0, a1 = area(v0), area(v1)
    for it in range(12):
        if verbose:
            print(f"  trim C2: {v1:.4f} A-t -> area {a1 * 1e12:.5f} um^2")
        if abs(a1 / target_area - 1) < tol:
            break
        # area ~ (defocus)^2: iterate on sqrt(area), which is linear in C2
        s0, s1, st = np.sqrt(a0), np.sqrt(a1), np.sqrt(target_area)
        v0, v1 = v1, v1 + (st - s1) * (v1 - v0) / (s1 - s0)
        a0, a1 = a1, area(v1)
    out = {**ex, "C2": v1}
    col.set_excitation(out)
    return out

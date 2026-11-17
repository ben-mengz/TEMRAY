"""Wavefront phase of a coherent, axisymmetric electron beam through one lens
(geometric optics / eikonal), from traced rays.

Physics
-------
For a beam that is axisymmetric and enters with zero canonical angular
momentum (a parallel beam along the axis, or a point source on the axis),
Busch's theorem gives p_phi + q A_phi = 0 everywhere.  The canonical
transverse momentum is then purely radial and equal to the kinetic one, so on
any plane z = const the wave phase phi satisfies (exactly, not paraxially)

    d phi = k n_u du,          k = p / hbar = 2 pi / lambda,

where u is the signed radial coordinate in the (Larmor-rotated) meridional
plane of the ray and n_u the corresponding direction cosine.  Integrating
along a dense meridional fan of rays (parameter rho = start radius, or start
angle for a point source) gives the phase on that plane.

Wave aberration: with the reference sphere centred on the paraxial image point
(z_ref, on axis), the wave aberration of the ray with parameter rho is

    W(rho) = -k * integral_0^rho  eps  d n_u,

eps = transverse ray error (signed u) on the plane z_ref.  For an aberration-
free lens all eps = 0 and W = 0.  Fitting W = c2 n^2 + c4 n^4 + c6 n^6
(n = n_u at z_ref, ~ the convergence angle) gives the spherical aberration
coefficient and the defocus from z_ref.  Reported in the usual convention
Cs > 0 for a round lens (outer rays focused too strongly): Cs = -4 c4 / k,
defocus = -2 c2 / k (> 0: best paraxial-fit focus lies downstream of z_ref).

Limits: geometric optics (no diffraction; invalid right at the caustic),
monochromatic (nominal energy), axisymmetric beams only (no tilt, no
incoherent angular spread at each point).
"""
import math

import numpy as np

from .column import Column
from .paraxial import transfer
from .constants import kinematics


def _cumtrapz(y, x):
    out = np.zeros_like(y)
    out[1:] = np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))
    return out


def _larmor_theta(col, z0, z1, kq, n=4001):
    """Paraxial Larmor angle theta(z) from z0, as an interpolant."""
    zz = np.linspace(z0, z1, n)
    b = col.axis_B(zz)
    th = np.concatenate([[0.0], np.cumsum(-0.5 * kq * 0.5 * (b[1:] + b[:-1]) * np.diff(zz))])
    return lambda z: np.interp(z, zz, th)


def _meridional(x, y, nx, ny, theta):
    """Signed radius u and direction cosine n_u in the meridional plane.

    |u| = r and |n_u| = |n_r| are exact; only the sign comes from projecting on
    the paraxially rotated meridional direction (robust: rays stay in their plane
    outside the field and close to it inside)."""
    e = np.exp(-1j * theta)
    w = (x + 1j * y) * e
    r = np.abs(x + 1j * y)
    s = np.where(w.real >= 0, 1.0, -1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        nr = np.where(r > 0, (x * nx + y * ny) / np.where(r > 0, r, 1), ((nx + 1j * ny) * e).real)
    nr = np.where(r > 0, nr * s, nr)
    return s * r, nr


def wavefront(table, name, NI, kV, kind, rho_max, z_in, z_ref=None, n_fan=801):
    """Phase maps of a coherent axisymmetric beam through one lens table.

    kind     "parallel": plane wave on the input plane, rho = start radius [m]
             "point"   : point source on the axis at z_in, rho = start angle [rad]
    rho_max  edge of the beam (radius or half-angle)
    z_ref    reference image point; default: paraxial focus (parallel) or the
             Gaussian image of the source (point)
    Returns a dict (SI units) or raises ValueError when not defined.
    """
    za, zb = table.z_lines[0], table.z_lines[-1]
    kin = kinematics(kV * 1e3)
    kq, lam = kin["kq"], kin["wavelength"]
    k = 2 * math.pi / lam
    col0 = Column([table], z_source=min(z_in, za) - 1e-3, z_end=zb + 1e-3, tube_radius=table.r_track)
    col0.set_excitation({name: NI})
    if z_ref is None:
        if kind == "parallel":
            M, _ = transfer(col0, za, zb, kq)
            if M[1, 0] >= 0:
                raise ValueError("lens does not focus a parallel beam (no real focus)")
            z_ref = zb - M[0, 0] / M[1, 0]
        else:
            M, _ = transfer(col0, z_in, zb, kq)
            d = -M[0, 1] / M[1, 1] if M[1, 1] != 0 else -1
            if not d > 0:
                raise ValueError("no real image of the point source behind the field region")
            z_ref = zb + d
    # plane on which the incoming phase is shown
    if kind == "parallel":
        z_pin = z_in
    else:
        if not z_in < za - 1e-6:
            raise ValueError("point source must lie upstream of the field region")
        z_pin = za
    if not z_ref > z_pin + 1e-6:
        raise ValueError("reference image plane is not downstream of the input")

    rho = np.linspace(0.0, rho_max, n_fan)
    n = rho.size
    if kind == "parallel":
        x0, a0 = rho, np.zeros(n)
    else:
        x0, a0 = np.zeros(n), rho
    rays = dict(x=x0, y=np.zeros(n), z=np.full(n, z_in), nx=np.sin(a0), ny=np.zeros(n), nz=np.cos(a0),
                kq=np.full(n, kq))
    col = Column([table], z_source=z_in, z_end=z_ref + 1e-4, tube_radius=table.r_track)
    if z_pin > z_in:
        col.add_monitor("pin", z_pin)
    col.add_monitor("ref", z_ref)
    col.set_excitation({name: NI})
    res = col.trace(rays, tol_x=1e-11)
    theta = _larmor_theta(col, z_in, z_ref + 1e-4, kq)

    def plane(tag, z):
        if tag == "pin" and z_pin == z_in:
            return x0, np.zeros(n), np.sin(a0), np.zeros(n), np.ones(n, bool)
        x, y, nx, ny, nz, s, ok = res.at(tag)
        return x, y, nx, ny, ok

    xi, yi, nxi, nyi, oki = plane("pin", z_pin)
    xr, yr, nxr, nyr, okr = plane("ref", z_ref)
    ok = oki & okr
    m = int(np.argmin(ok)) if not ok.all() else n          # keep the contiguous transmitted part
    if m < 8:
        raise ValueError("too few rays reach the reference plane (beam clipped by the bore?)")
    sl = slice(0, m)
    u_in, nu_in = _meridional(xi[sl], yi[sl], nxi[sl], nyi[sl], theta(z_pin))
    eps, nu_ref = _meridional(xr[sl], yr[sl], nxr[sl], nyr[sl], theta(z_ref))
    rho = rho[sl]
    phi_in = k * _cumtrapz(nu_in, u_in)                    # phase on the input plane, 0 on axis
    W = -k * _cumtrapz(eps, nu_ref)                         # wave aberration [rad]
    # fit W = c2 a^2 + c4 a^4 + c6 a^6 with a = n_u at the reference plane
    a = nu_ref
    A = np.stack([a ** 2, a ** 4, a ** 6], 1)
    c, *_ = np.linalg.lstsq(A, W, rcond=None)
    fit = A @ c
    out = dict(kind=kind, lam=lam, k=k, z_in=z_in, z_pin=z_pin, z_ref=z_ref, rho=rho,
               u_in=u_in, phi_in=phi_in, eps=eps, a_ref=a, W=W, W_fit=fit,
               c2=c[0], c4=c[1], c6=c[2], Cs=-4 * c[1] / k, defocus=-2 * c[0] / k,
               W_pv_waves=float((W.max() - W.min()) / (2 * math.pi)),
               W_rms_waves=float(np.sqrt(np.mean((W - W.mean()) ** 2)) / (2 * math.pi)),
               fit_resid_waves=float(np.abs(W - fit).max() / (2 * math.pi)),
               n_rays=int(m), clipped=bool(m < n))
    if kind == "point":                                      # analytic incoming sphere for comparison
        d = z_pin - z_in
        out["phi_in_sphere"] = k * (np.sqrt(u_in ** 2 + d ** 2) - d)
    return out


# --------------------------------------------------------------------------
# wave-optical probe on a detector plane
# --------------------------------------------------------------------------
def _pupil(w, weight):
    """|a| grid of the fan, W(|a|) and amplitude A(|a|) as cubic splines.

    Electrons are distributed over the fan parameter rho with density
    weight(rho) * rho (2D pupil); energy conservation into exit angle a gives
    |A(a)|^2 a da = weight(rho) rho drho."""
    from scipy.interpolate import CubicSpline
    a = np.abs(w["a_ref"])
    keep = np.concatenate([[True], np.diff(a) > 0])          # |a| must increase with rho
    a, rho, W = a[keep], w["rho"][keep], w["W"][keep]
    rho_a = CubicSpline(a, rho)
    W_a = CubicSpline(a, W)
    def amp(x):
        r = rho_a(x)
        dr = rho_a(x, 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            q = np.where(x > 0, weight(r) * r * dr / np.where(x > 0, x, 1), weight(r) * dr ** 2)
        return np.sqrt(np.clip(q, 0, None))
    return a[-1], W_a, amp, rho_a


def probe(w, z_det, weight=None, budget=6e7, n_out=600, dr_div=5):
    """Complex wave psi(r) on the plane z_det from the pupil phase of `w` (see wavefront()).

    Debye integral about the reference focus z_ref (field-free propagation from the
    reference plane, small-angle-exact phase):

        psi(r) = int_0^amax  A(a) exp(i chi(a)) J0(k a r) a da,
        chi(a) = W(a) + k dz (sqrt(1 - a^2) - 1),   dz = z_det - z_ref.

    Stationary phase of this integral returns the traced rays (u = -chi'/k), so the
    sign conventions of W and dz are tied to the ray data.  Sampling: dr = lambda/(5 amax),
    da from the largest phase rate k (r_geo + r_ext).  If the work N_r * N_a exceeds
    `budget`, nothing is computed and the returned dict says why (ok=False) and gives
    the largest convergence angle that fits."""
    from scipy.special import j0
    weight = weight or (lambda r: np.ones_like(np.asarray(r, float)))
    k, lam = w["k"], w["lam"]
    dz = z_det - w["z_ref"]
    amax, W_a, amp, rho_a = _pupil(w, weight)
    af = np.linspace(0, amax, 4001)
    chi_p = W_a(af, 1) + k * dz * (-af / np.sqrt(1 - af ** 2))
    u = -chi_p / k                                              # geometric ray positions on z_det
    A2 = amp(af) ** 2 * af
    r_geo = float(np.abs(u).max())
    r_diff = 8 * lam / amax
    ext = 1.3 * r_geo + r_diff
    dr = lam / (dr_div * amax)
    n_r = int(ext / dr) + 1
    da = math.pi / (4 * k * (r_geo + ext))
    n_a = int(amax / da) + 1
    info = dict(dz=dz, amax=amax, r_geo=r_geo, ext=ext, n_r=n_r, n_a=n_a, work=float(n_r) * n_a,
                lam=lam, z_det=z_det, z_ref=w["z_ref"])
    # geometric reference: radius containing 50 % of the electrons (rays, same weights)
    order = np.argsort(np.abs(u))
    cw = np.cumsum(A2[order]); cw /= cw[-1]
    info["r50_geo"] = float(np.abs(u)[order][np.searchsorted(cw, 0.5)])
    if info["work"] > budget:
        # largest convergence angle that fits: work ~ (ext/dr) (amax/da), scale amax down
        def work(s):
            sel = af <= s * amax
            rg = float(np.abs(u[sel]).max()) if sel.any() else 0.0
            e = 1.3 * rg + 8 * lam / (s * amax)
            return (e / (lam / (5 * s * amax))) * (s * amax / (math.pi / (4 * k * (rg + e))))
        lo, hi = 1e-4, 1.0
        for _ in range(50):
            mid = math.sqrt(lo * hi)
            lo, hi = (mid, hi) if work(mid) <= budget else (lo, mid)
        info.update(ok=False, amax_fit=lo * amax, rho_fit=float(rho_a(lo * amax)),
                    why=(f"the wave on this plane has fringes on the lambda/(2a) = {lam/(2*amax)*1e12:.2g} pm scale across a "
                         f"{2*ext*1e6:.3g} um wide region ({info['work']:.1e} operations)"))
        return info
    a = np.linspace(0, amax, n_a)
    wq = np.full(n_a, a[1] - a[0]); wq[[0, -1]] *= 0.5            # trapezoid
    g = amp(a) * np.exp(1j * (W_a(a) + k * dz * (np.sqrt(1 - a ** 2) - 1))) * a * wq
    r = np.arange(n_r) * dr
    psi = np.empty(n_r, complex)
    step = max(1, int(2e7 // n_a))
    for i in range(0, n_r, step):
        psi[i:i + step] = j0(k * np.outer(r[i:i + step], a)) @ g
    I = np.abs(psi) ** 2
    tot = np.sum(I * r) * dr
    I /= tot * 2 * math.pi                                       # normalised: int I 2 pi r dr = 1
    ce = np.cumsum(I * r) * dr * 2 * math.pi
    info["r50_wave"] = float(r[np.searchsorted(ce, 0.5 * ce[-1])])
    info["airy_r0"] = 3.8317 / (k * amax)                         # first zero of an ideal (W = 0, dz = 0) probe
    ph = np.angle(psi * np.exp(-1j * np.angle(psi[0])))           # phase relative to the centre
    idx = np.unique(np.linspace(0, n_r - 1, min(n_r, n_out)).astype(int))
    info.update(ok=True, r=r[idx], I=I[idx], phase=ph[idx], phase_unwrapped=np.unwrap(ph)[idx],
                psi=psi, r_full=r, I_full=I)
    return info

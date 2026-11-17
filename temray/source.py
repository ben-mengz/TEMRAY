"""Weighted representative rays and dose bookkeeping.

Tracking every electron of a real exposure is pointless for beam optics: the
electrons are independent, so the beam is described by a phase-space density
that N representative rays sample.  Ray i carries a statistical weight w_i
(fraction of the emitted current it stands for); the exposure fixes how many
real electrons one unit of weight represents.
"""
import numpy as np
from .constants import QE, ME, C


def exposure_electrons(current_A=1e-9, time_s=1.0):
    return current_A * time_s / QE


def make_rays(n, T_eV=200e3, sigma_src=15e-9, alpha_max=1.5e-3, alpha_core=None,
              core_fraction=0.9, dE_rms=0.3, seed=0, z=0.0):
    """Gaussian virtual source with uniform angular intensity inside the emission
    half-angle alpha_max, plus a Gaussian energy spread.

    Stratified importance sampling: if alpha_core is given, `core_fraction` of
    the rays are placed inside the small cone that can pass the beam-defining
    aperture and the rest in the surrounding annulus.  Each ray's weight is the
    solid-angle fraction of its stratum divided by the number of rays in it, so
    weighted sums are unbiased estimates for the full emission cone
    (sum of all weights = 1) while almost all computing goes into rays that
    actually reach the specimen.
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(0, sigma_src, n)
    y = rng.normal(0, sigma_src, n)
    if alpha_core is None or alpha_core >= alpha_max:
        rho = alpha_max * np.sqrt(rng.random(n))
        w = np.full(n, 1.0 / n)
    else:
        nc = int(round(n * core_fraction))
        fc = (alpha_core / alpha_max) ** 2
        u = rng.random(n)
        rho = np.empty(n)
        rho[:nc] = alpha_core * np.sqrt(u[:nc])
        rho[nc:] = alpha_max * np.sqrt(fc + (1 - fc) * u[nc:])
        w = np.concatenate([np.full(nc, fc / nc), np.full(n - nc, (1 - fc) / max(n - nc, 1))])
    phi = rng.uniform(0, 2 * np.pi, n)
    sx, sy = rho * np.cos(phi), rho * np.sin(phi)
    nz = 1.0 / np.sqrt(1.0 + sx * sx + sy * sy)
    T = T_eV + rng.normal(0, dE_rms, n) if dE_rms > 0 else np.full(n, float(T_eV))
    g = 1.0 + T / (ME * C * C / QE)
    kq = -QE / (np.sqrt(g * g - 1.0) * ME * C)
    return dict(x=x, y=y, z=np.full(n, z), nx=sx * nz, ny=sy * nz, nz=nz, kq=kq, w=w, T=T)


def dose_report(x, y, w, valid, n_electrons, bins=64, half_width=None):
    """Dose statistics at a plane.  Weights are rescaled so that the rays that
    arrive carry `n_electrons` in total (the exposure is specified at this plane)."""
    x, y, w = x[valid], y[valid], w[valid]
    e_per_w = n_electrons / w.sum()
    we = w * e_per_w                                   # electrons per ray
    cx, cy = np.average(x, weights=we), np.average(y, weights=we)
    r = np.hypot(x - cx, y - cy)
    r_rms = np.sqrt(np.average(r * r, weights=we))
    order = np.argsort(r)
    cum = np.cumsum(we[order]) / we.sum()
    r50, r95, r100 = (r[order][np.searchsorted(cum, q)] for q in (0.5, 0.95, 0.999999))
    hw = half_width or 1.25 * r100
    H, xe, ye = np.histogram2d(x - cx, y - cy, bins=bins, range=[[-hw, hw]] * 2, weights=we)
    pix = (2 * hw / bins) ** 2
    dose_map = H / pix * 1e-20                         # electrons per square angstrom
    n_eff = we.sum() ** 2 / (we * we).sum()            # Kish effective sample size
    area_rms = 2 * np.pi * r_rms**2                    # exact for a uniform disc
    return dict(n_rays=int(valid.sum()), n_eff=float(n_eff), electrons_per_ray=float(we.mean()),
                centroid=(cx, cy), r_rms=r_rms, r50=r50, r95=r95, r_max=r100,
                area_rms_disc=area_rms, area_edge=np.pi * r100**2,
                mean_dose_rms_disc=n_electrons / area_rms * 1e-20,
                mean_dose_edge=n_electrons / (np.pi * r100**2) * 1e-20,
                dose_map=dose_map, extent=hw, e_per_weight=e_per_w)


def make_beam(n, T_eV=200e3, profile="disc", size=1e-3, angular="parallel", alpha=1e-3,
              dE_rms=0.0, x0=0.0, y0=0.0, tilt_x=0.0, tilt_y=0.0, seed=0, z=0.0):
    """Electron ensemble for a single lens (same ray dict as make_rays, equal weights).

    profile  "disc"     : uniform disc of radius `size` [m]
             "gaussian" : Gaussian, sigma = `size` per transverse axis
             "point"    : all electrons start at (x0, y0)
    angular  "parallel" : all directions along (tilt_x, tilt_y)
             "cone"     : uniform in solid angle inside half-angle `alpha` [rad]
             "gaussian" : Gaussian slopes, sigma = `alpha` per axis
    dE_rms   Gaussian energy spread [eV]; tilt_* are mean slopes dx/dz, dy/dz.
    """
    rng = np.random.default_rng(seed)
    if profile == "disc":
        rr, ph = size * np.sqrt(rng.random(n)), rng.uniform(0, 2 * np.pi, n)
        x, y = rr * np.cos(ph), rr * np.sin(ph)
    elif profile == "gaussian":
        x, y = rng.normal(0, size, n), rng.normal(0, size, n)
    elif profile == "point":
        x, y = np.zeros(n), np.zeros(n)
    else:
        raise ValueError(f"profile {profile!r}")
    if angular == "parallel":
        sx, sy = np.zeros(n), np.zeros(n)
    elif angular == "cone":
        th, ph = np.arccos(1 - rng.random(n) * (1 - np.cos(alpha))), rng.uniform(0, 2 * np.pi, n)
        sx, sy = np.tan(th) * np.cos(ph), np.tan(th) * np.sin(ph)
    elif angular == "gaussian":
        sx, sy = rng.normal(0, alpha, n), rng.normal(0, alpha, n)
    else:
        raise ValueError(f"angular {angular!r}")
    sx, sy = sx + tilt_x, sy + tilt_y
    nz = 1.0 / np.sqrt(1.0 + sx * sx + sy * sy)
    T = T_eV + rng.normal(0, dE_rms, n) if dE_rms > 0 else np.full(n, float(T_eV))
    g = 1.0 + T / (ME * C * C / QE)
    kq = -QE / (np.sqrt(g * g - 1.0) * ME * C)
    return dict(x=x + x0, y=y + y0, z=np.full(n, z), nx=sx * nz, ny=sy * nz, nz=nz, kq=kq,
                w=np.full(n, 1.0 / n), T=T)

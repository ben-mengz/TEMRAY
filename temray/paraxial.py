"""Independent paraxial model built from the on-axis field only.

In the Larmor frame the paraxial ray equation for a magnetic round lens is
    u'' + (B(z) / (2 B_rho))^2 u = 0,        theta' = -(q/p) B(z) / 2,
with w = x + i y = u exp(i theta).  It is used (a) to pick lens excitations and
(b) as a cross-check of the full 3D Boris tracer in the small-angle limit.
"""
import numpy as np
import numba


@numba.njit
def _rk4(M, k, H):
    # k sampled at spacing H/2; state rows (u, u') for two principal rays
    a00, a01, a10, a11 = M[0, 0], M[0, 1], M[1, 0], M[1, 1]
    for i in range((k.size - 1) // 2):
        k0, k1, k2 = k[2 * i], k[2 * i + 1], k[2 * i + 2]
        for col in range(2):
            u = a00 if col == 0 else a01
            v = a10 if col == 0 else a11
            p1 = v;                 q1 = -k0 * u
            p2 = v + 0.5 * H * q1;  q2 = -k1 * (u + 0.5 * H * p1)
            p3 = v + 0.5 * H * q2;  q3 = -k1 * (u + 0.5 * H * p2)
            p4 = v + H * q3;        q4 = -k2 * (u + H * p3)
            u += H * (p1 + 2 * p2 + 2 * p3 + p4) / 6
            v += H * (q1 + 2 * q2 + 2 * q3 + q4) / 6
            if col == 0:
                a00, a10 = u, v
            else:
                a01, a11 = u, v
    out = np.empty((2, 2))
    out[0, 0] = a00; out[0, 1] = a01; out[1, 0] = a10; out[1, 1] = a11
    return out


def transfer(col, z_a, z_b, kq, step=5e-6):
    """Paraxial transfer matrix [[A, B], [C, D]] from z_a to z_b and Larmor angle."""
    M = np.eye(2)
    theta = 0.0
    z = z_a
    edges = sorted({z_a, z_b} | {e for t in col.tables for e in (t.z_lines[0], t.z_lines[-1])
                                 if z_a < e < z_b})
    for a, b in zip(edges[:-1], edges[1:]):
        mid = 0.5 * (a + b)
        if any(t.z_lines[0] < mid < t.z_lines[-1] for t in col.tables):
            n = max(2, int(np.ceil((b - a) / step)))
            zz = np.linspace(a, b, 2 * n + 1)
            B = col.axis_B(zz)
            M = _rk4(M, (0.5 * kq * B) ** 2, (b - a) / n)
            h = (b - a) / (2 * n)
            theta += -0.5 * kq * h / 3 * (B[0] + B[-1] + 4 * B[1::2].sum() + 2 * B[2:-1:2].sum())
        else:
            M = np.array([[1.0, b - a], [0.0, 1.0]]) @ M
    return M, theta

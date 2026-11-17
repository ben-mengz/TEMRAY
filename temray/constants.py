"""Physical constants and relativistic beam kinematics (SI units)."""
import math

C = 299_792_458.0            # m/s
QE = 1.602_176_634e-19       # C
ME = 9.109_383_7015e-31      # kg
MU0 = 4e-7 * math.pi * (1 + 5.5e-10)   # T m / A  (CODATA 2018)
MEC2_EV = ME * C * C / QE    # 510 998.95 eV


def kinematics(kinetic_eV):
    """Return dict with gamma, beta, speed, momentum, rigidity for an electron."""
    gamma = 1.0 + kinetic_eV / MEC2_EV
    bg = math.sqrt(gamma * gamma - 1.0)
    p = bg * ME * C
    return dict(
        T_eV=kinetic_eV,
        gamma=gamma,
        beta=bg / gamma,
        v=bg / gamma * C,
        p=p,
        brho=p / QE,                    # magnetic rigidity |p|/e  [T m]
        kq=-QE / p,                     # q/p for an electron      [1/(T m)]
        wavelength=6.626_070_15e-34 / p,
    )


def momentum_from_T(kinetic_eV):
    gamma = 1.0 + kinetic_eV / MEC2_EV
    return math.sqrt(gamma * gamma - 1.0) * ME * C

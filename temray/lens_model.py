"""One-call lens model: parameter set + excitation in, magnetic field out.

    from temray.lens_model import lens_field
    B = lens_field("params/ppt_lens_80mm.json", NI=2000)    # or a dict / LensParams
    Br, Bz = B(r, z)              # tesla; r, z in metres, z = absolute column coordinate
    B.axis(z)                     # on-axis B_z
    B.optics(kV=200)              # paraxial focal length, focus, Larmor rotation
    col = B.column(z_source, z_end); col.trace(rays)       # 3D ray tracing

The FE solve is done once per geometry (cached on disk in `cache_dir`); a new
NI only rescales the field.  PARAMS lists every input with unit and meaning;
the GUI (gui/index.html) shows the same list next to the current values.
"""
import json
import math
import os

import numpy as np

from .lens import LensParams
from .fem import solve_lens

# (key, unit, default, meaning).  Lengths: mm in JSON/dict input, m in LensParams.
PARAMS = [
    # --- placement / bookkeeping
    ("name", "-", "LENS", "coil (circuit) name; the excitation key in Column.set_excitation"),
    ("z_c", "mm", 0.0, "position of the gap centre along the optical axis (column z, beam goes +z)"),
    # --- yoke
    ("r_bore", "mm", None, "bore radius = distance from the optical axis to the iron (both poles unless overridden)"),
    ("r_out", "mm", None, "outer radius of the yoke"),
    ("t_shell", "mm", None, "wall thickness of the outer cylinder"),
    ("h_up", "mm", None, "gap centre -> outer face of the upper (beam-entrance) plate"),
    ("h_dn", "mm", None, "gap centre -> outer face of the lower (beam-exit) plate"),
    ("t_plate_up", "mm", None, "upper plate thickness"),
    ("t_plate_dn", "mm", None, "lower plate thickness"),
    # --- pole pieces (same keys for "up" and "dn")
    ("up.gap / dn.gap", "mm", None, "gap centre -> pole face (full gap = up.gap + dn.gap)"),
    ("up.r_face / dn.r_face", "mm", None, "outer radius of the flat pole face"),
    ("up.flank / dn.flank", "mm", None, "[[r, d], ...] cone vertices, d = distance from the gap centre; last = pole root"),
    ("up.r_bore / dn.r_bore", "mm", "= r_bore", "optional bore radius of this pole and its plate (asymmetric bores)"),
    # --- coil
    ("coil_r0 / coil_r1", "mm", "window", "coil inner / outer radius; null = fill the winding window"),
    ("coil_d_up / coil_d_dn", "mm", "window", "coil top above / bottom below the gap centre; null = plate inner faces"),
    # --- material and numerics
    ("mur", "-", 4000.0, "relative permeability of the (linear, non-saturating) iron"),
    ("r_track", "mm", "= smallest bore", "radius of the field table / tracking region"),
    ("margin_z", "mm", 15.0, "air beyond each plate inside the FE box (also the table's z extent)"),
    ("margin_r", "mm", 25.0, "air beyond r_out inside the FE box"),
    # --- function arguments (not geometry)
    ("NI", "A-turns", None, "coil excitation (ampere-turns); the field is linear in NI"),
    ("refine", "-", 2.0, "mesh / table refinement (1 coarse ... 6 fine; 2 = validated default)"),
    ("kV", "kV", 200.0, "electron accelerating voltage (only for optics / tracing)"),
]


def _as_params(params):
    if isinstance(params, LensParams):
        return params
    if isinstance(params, (str, os.PathLike)):
        return LensParams.load(params)
    d = dict(params)
    d.setdefault("unit", "mm")              # GUI / docs use mm
    return LensParams.from_dict(d)


class LensField:
    """Field of one parametrised lens at excitation NI (tesla, metres)."""

    def __init__(self, params, NI, refine=2.0, cache_dir="cache", verbose=False):
        self.params = _as_params(params)
        self.NI = float(NI)
        self.table = solve_lens(self.params, refine=refine, cache_dir=cache_dir, verbose=verbose)
        self.coef = self.table.coef({self.params.name: self.NI}, "smooth")

    @property
    def domain(self):
        """(r_max, z_min, z_max) of the field table [m]; outside it __call__ gives NaN."""
        return self.table.r_track, self.table.z_lines[0], self.table.z_lines[-1]

    def __call__(self, r, z):
        r, z = np.broadcast_arrays(np.asarray(r, float), np.asarray(z, float))
        br, bz = self.table.eval_smooth(self.coef, np.abs(r), z)
        rm, z0, z1 = self.domain
        out = (np.abs(r) > rm * (1 + 1e-12)) | (z < z0) | (z > z1)
        br, bz = np.where(out, np.nan, br * np.sign(r + (r == 0))), np.where(out, np.nan, bz)
        return br, bz

    def axis(self, z):
        return self(np.zeros_like(np.asarray(z, float)), z)[1]

    def column(self, z_source=None, z_end=None, tube_radius=None):
        """A temray Column holding only this lens, excitation already set."""
        from .column import Column
        rm, z0, z1 = self.domain
        col = Column([self.table], z_source=z0 if z_source is None else z_source,
                     z_end=z1 if z_end is None else z_end, tube_radius=rm if tube_radius is None else tube_radius)
        col.set_excitation({self.params.name: self.NI})
        return col

    def optics(self, kV=200.0):
        """Paraxial focal length, image-side focus z (parallel beam in), Larmor rotation."""
        from .constants import kinematics
        from .paraxial import transfer
        kq = kinematics(kV * 1e3)["kq"]
        _, z0, z1 = self.domain
        M, th = transfer(self.column(), z0, z1, kq)
        c = M[1, 0]
        return dict(focal_length=-1 / c if c else math.inf, image_focus_z=z1 - M[0, 0] / c if c else math.inf,
                    larmor_rotation_deg=math.degrees(th), M=M)


def lens_field(params, NI, refine=2.0, cache_dir="cache", verbose=False):
    """params: LensParams, dict (lengths in mm unless "unit": "m") or JSON path."""
    return LensField(params, NI, refine=refine, cache_dir=cache_dir, verbose=verbose)


def params_doc():
    """PARAMS as a list of dicts (for the GUI)."""
    return [dict(key=k, unit=u, default=d, meaning=m) for k, u, d, m in PARAMS]


if __name__ == "__main__":
    print(json.dumps(params_doc(), indent=1, ensure_ascii=False))

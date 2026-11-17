"""A representative 1.5 m, 200 kV conventional TEM column.

z = 0 is the (virtual) source after the accelerator, the beam travels along +z
and the viewing screen is at z = 1.5 m.

    COND   C1 + C2 condensers sharing one yoke and the pole plate between them
           -> one combined field solve with two unit-coil solutions
    OBJ    objective lens, gap centre 6 mm below the specimen (z = 0.5), i.e. a
           weak-pre-field objective that keeps the linear iron below saturation
    INT1, INT2, PROJ   intermediate lenses and projector (separate yokes)

Geometry is rectilinear (rectangular pole pieces) and the iron is linear; the
dimensions are plausible but are not those of any commercial instrument.
"""
import os
import numpy as np

from .geometry import Circuit, add_lens
from .fields import solve_circuit, FieldTable
from .column import Column

Z_SPECIMEN = 0.500
Z_OBJ = 0.506          # objective gap centre
Z_SA = 0.620
Z_SCREEN = 1.500


def circuits(refine=1.0, mur=4000.0):
    out = []
    lens = dict(r_bore=4e-3, r_pole=22e-3, r_coil0=28e-3, r_coil1=58e-3, r_out=74e-3,
                half_len=50e-3, t_plate=12e-3, t_shell=12e-3)

    c = Circuit("COND", z_min=0.135, z_max=0.365, r_max=0.100, r_track=4e-3, mur=mur)
    add_lens(c, "C1", 0.200, gap=4e-3, **lens)                    # plates at 0.150 and 0.250
    add_lens(c, "C2", 0.300, gap=12e-3, **lens)                   # shares the plate at 0.250
    out.append(c)

    c = Circuit("OBJ", z_min=Z_OBJ - 0.075, z_max=Z_OBJ + 0.075, r_max=0.105, r_track=3e-3, mur=mur,
                hz_min=0.15e-3)
    add_lens(c, "OBJ", Z_OBJ, gap=6e-3, r_bore=3e-3, r_pole=26e-3, r_coil0=32e-3,
             r_coil1=62e-3, r_out=80e-3, half_len=60e-3, t_plate=15e-3, t_shell=14e-3)
    out.append(c)

    small = dict(r_bore=4e-3, r_pole=20e-3, r_coil0=26e-3, r_coil1=50e-3, r_out=64e-3,
                 half_len=40e-3, t_plate=10e-3, t_shell=10e-3)
    for name, zc, gap in (("INT1", 0.700, 8e-3), ("INT2", 0.820, 8e-3), ("PROJ", 0.950, 5e-3)):
        c = Circuit(name, z_min=zc - 0.055, z_max=zc + 0.055, r_max=0.085, r_track=4e-3, mur=mur)
        add_lens(c, name, zc, gap=gap, **small)
        out.append(c)
    return [c.refined(refine) if refine != 1.0 else c for c in out]


def save_tables(tables, path):
    d = {}
    for t in tables:
        d[f"{t.name}/z"] = t.z_lines
        d[f"{t.name}/coef"] = t.coef_unit
        d[f"{t.name}/smooth"] = t.smooth_unit
        d[f"{t.name}/smooth_z"] = t.smooth_z
        d[f"{t.name}/meta"] = np.array([t.dr, t.nr])
        d[f"{t.name}/coils"] = np.array(t.coil_names)
        d[f"{t.name}/info"] = np.array(repr(t.info))
    np.savez_compressed(path, names=np.array([t.name for t in tables]), **d)


def load_tables(path):
    f = np.load(path)
    out = []
    for n in f["names"]:
        dr, nr = f[f"{n}/meta"]
        out.append(FieldTable(str(n), [str(s) for s in f[f"{n}/coils"]], f[f"{n}/z"], float(dr),
                              int(nr), f[f"{n}/coef"], eval(str(f[f"{n}/info"])),
                              f[f"{n}/smooth"], f[f"{n}/smooth_z"]))
    return out


def get_tables(refine=2.0, z_stride=4, cache_dir="cache", verbose=True):
    """Solve all circuits (or load the cached polynomial tables)."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"tables_refine{refine:g}_stride{z_stride}.npz")
    if os.path.exists(path):
        return load_tables(path)
    tables = [solve_circuit(c, verbose=verbose, z_stride=z_stride) for c in circuits(refine)]
    save_tables(tables, path)
    return tables


def make_column(tables, c2_aperture=50e-6, z_objective_aperture=0.512, field_mode="smooth"):
    col = Column(tables, z_source=0.0, z_end=Z_SCREEN, tube_radius=30e-3, field_mode=field_mode)
    col.add_aperture("gun aperture", 0.100, 100e-6)       # fixed, in a field-free gap
    col.add_aperture("C2 aperture", 0.340, c2_aperture)   # beam-defining, inside the C2 fringe field
    col.add_monitor("specimen", Z_SPECIMEN)
    col.add_aperture("objective aperture", z_objective_aperture, 30e-6)   # inside the objective field
    col.add_aperture("SA aperture", Z_SA, 200e-6)
    col.add_monitor("SA plane", Z_SA)
    return col

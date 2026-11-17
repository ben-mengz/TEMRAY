"""Rotationally symmetric magnetic circuits described by axis-aligned rectangles
in the (r, z) half-plane, and the structured, material-aligned grid built from them.

A *circuit* is everything that must be solved together: all iron that is
magnetically connected plus every coil that drives it.  Lenses that share a yoke
or pole plate therefore live in ONE circuit and get ONE combined field solve
(with one unit-excitation solution per coil).
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Rect:
    r0: float
    r1: float
    z0: float
    z1: float
    kind: str            # "iron" or "coil"
    coil: int = -1       # coil index inside the circuit (kind == "coil")


@dataclass
class Circuit:
    name: str
    z_min: float
    z_max: float
    r_max: float
    r_track: float                       # bore/liner radius: tracking region is r < r_track
    rects: list = field(default_factory=list)
    coil_names: list = field(default_factory=list)
    focus: list = field(default_factory=list)   # [(z0, z1)] pole gaps -> finest axial mesh
    focus_r: list = field(default_factory=list) # radii of pole-piece edges -> fine radial mesh
    mur: float = 4000.0                  # linear relative permeability of the iron
    # mesh controls
    nr_track: int = 16                   # uniform radial cells for 0 < r < r_track
    hz_min: float = 0.2e-3               # axial cell size inside the gaps
    hz_max: float = 4e-3
    hr_max: float = 5e-3
    grow: float = 0.12                   # cell-size growth per unit distance

    def add_coil(self, name, r0, r1, z0, z1):
        self.coil_names.append(name)
        self.rects.append(Rect(r0, r1, z0, z1, "coil", len(self.coil_names) - 1))

    def add_iron(self, r0, r1, z0, z1):
        self.rects.append(Rect(r0, r1, z0, z1, "iron"))

    def refined(self, factor):
        """Copy with all mesh sizes divided by `factor` (for convergence studies)."""
        import copy
        c = copy.deepcopy(self)
        c.nr_track = int(round(self.nr_track * factor))
        c.hz_min /= factor
        c.hz_max /= factor
        c.hr_max /= factor
        return c


def add_lens(c: Circuit, name, zc, gap, r_bore, r_pole, r_coil0, r_coil1, r_out,
             half_len, t_plate, t_shell, left_plate=True, right_plate=True):
    """Add one iron-shrouded round lens (rectangular pole pieces) to circuit `c`.

    Iron: two pole tubes (r_bore..r_pole) separated by `gap` at zc, two end
    plates, outer shell.  Set left_plate/right_plate False when the neighbouring
    lens already supplied that (shared) plate.
    """
    zl, zr = zc - half_len, zc + half_len
    g0, g1 = zc - gap / 2, zc + gap / 2
    c.add_iron(r_bore, r_pole, zl + t_plate, g0)          # upper pole piece
    c.add_iron(r_bore, r_pole, g1, zr - t_plate)          # lower pole piece
    if left_plate:
        c.add_iron(r_bore, r_out, zl, zl + t_plate)
    if right_plate:
        c.add_iron(r_bore, r_out, zr - t_plate, zr)
    c.add_iron(r_out - t_shell, r_out, zl + t_plate, zr - t_plate)   # outer shell
    c.add_coil(name, r_coil0, r_coil1, zl + t_plate + 2e-3, zr - t_plate - 2e-3)
    c.focus.append((g0, g1))
    c.focus_r.append(r_pole)


# ----------------------------------------------------------------------------
# structured grid
# ----------------------------------------------------------------------------
def _fill(a, b, hfun):
    pts = [a]
    x = a
    while x < b - 1e-15:
        x += hfun(x)
        pts.append(x)
    pts = np.asarray(pts)
    if len(pts) > 2 and (b - pts[-2]) < 0.35 * (pts[-1] - pts[-2]):
        pts = np.delete(pts, -2)          # avoid a sliver cell at the end
    return a + (pts - a) * (b - a) / (pts[-1] - a)


def _lines(breaks, hfun):
    breaks = np.unique(np.round(np.asarray(breaks, float), 12))
    out = [breaks[:1]]
    for a, b in zip(breaks[:-1], breaks[1:]):
        out.append(_fill(a, b, hfun)[1:])
    return np.concatenate(out)


def build_grid(c: Circuit):
    """Return (r_lines, z_lines, mat) with mat[iz, ir] = 0 air, 1 iron, 2+k coil k.

    Every rectangle edge is a grid line, so each cell has a single material.
    The bore region 0..r_track is uniform in r (O(1) lookup while tracking).
    """
    def hz(z):
        d = min(max(z0 - z, z - z1, 0.0) for z0, z1 in c.focus)
        return min(c.hz_min + c.grow * d, c.hz_max)

    dr = c.r_track / c.nr_track

    def hr(r):
        h = dr + c.grow * (r - c.r_track)
        for rf in c.focus_r:
            h = min(h, 2 * dr + c.grow * abs(r - rf))
        return min(h, c.hr_max)

    zb = [c.z_min, c.z_max] + [v for R in c.rects for v in (R.z0, R.z1)]
    rb = [c.r_track, c.r_max] + [v for R in c.rects for v in (R.r0, R.r1)]
    assert min(rb) >= c.r_track - 1e-12, "material inside the tracking bore"
    zl = _lines(zb, hz)
    rl = np.concatenate([np.arange(c.nr_track) * dr, _lines(rb, hr)])
    rl[c.nr_track] = c.r_track

    rc = 0.5 * (rl[1:] + rl[:-1])
    zc = 0.5 * (zl[1:] + zl[:-1])
    mat = np.zeros((len(zc), len(rc)), dtype=np.int32)
    for R in c.rects:
        iz = (zc > R.z0) & (zc < R.z1)
        ir = (rc > R.r0) & (rc < R.r1)
        mat[np.ix_(iz, ir)] = 1 if R.kind == "iron" else 2 + R.coil
    return rl, zl, mat

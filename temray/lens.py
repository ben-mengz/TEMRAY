r"""Parametrised round magnetic lens with conical (polygonal) pole pieces.

The lens is described in the (r, z) half plane, z measured from the gap
centre ``z_c`` and increasing in the beam direction (downstream).  "up" is the
pole piece the beam meets first (smaller z), "dn" the one after the gap.

Cross-section (cf. parameterization_LENS.pptx; axis on the right)::

     r_out                                        r_bore   axis
       |<-------------------------------------------->|     :
       +----------------------------------------------+     :  z = -h_up
       |  top plate (t_plate_up)                      |     :
       |   +-----------------------------+-------+    |     :
       | s |                             | pole  |    |     :
       | h |          coil               | piece |\   |     :
       | e |                             |       | \__|     :  pole face at -gap_up
       | l |                             |   flank    gap   :
       | l |                             |       | /‾‾|     :  pole face at +gap_dn
       |   |                             |       |/   |     :
       |   +-----------------------------+-------+    |     :
       |  bottom plate (t_plate_dn)                   |     :
       +----------------------------------------------+     :  z = +h_dn

``r_bore`` is the distance from the optical axis to the iron (bore radius).
Each pole may override it (``Pole.r_bore``); the plate on that side then has
the same bore.  A pole piece (``Pole``) is: a flat face at distance ``gap`` from the gap
centre, from its bore radius out to ``r_face``; then a polygonal flank through the
``flank`` points (r, d), d = distance from the gap centre, r and d both
increasing; the last flank point is the pole root, from where the pole's
outer surface runs parallel to the axis (radius = last flank r) up to the
plate.  One flank point gives a single cone, two give the double cone of the
slides, more are allowed.  Upper and lower poles are independent, so the
lens may be symmetric or not.

``LensParams.polygons()`` returns the iron and coil polygons; the field solve
(``temray.fem.solve_polygons``) accepts any such polygons, so this class is
just the standard template, not the only possible geometry.
"""
from dataclasses import dataclass, field, asdict
import json
import numpy as np


@dataclass
class Pole:
    gap: float                      # gap centre -> pole face distance [m]
    r_face: float                   # outer radius of the flat pole face [m]
    flank: list                     # [(r, d), ...] flank vertices, last = pole root [m]
    r_bore: float = None            # bore radius of this pole and its plate; None -> LensParams.r_bore

    @property
    def r_root(self):
        return self.flank[-1][0]

    @property
    def d_root(self):
        return self.flank[-1][1]


@dataclass
class LensParams:
    name: str
    z_c: float                      # absolute z of the gap centre in the column [m]
    r_bore: float                   # bore radius (iron inner radius) [m]
    r_out: float                    # yoke outer radius [m]
    t_shell: float                  # outer cylinder wall thickness [m]
    h_up: float                     # gap centre -> outer face of the upper plate [m]
    h_dn: float                     # gap centre -> outer face of the lower plate [m]
    t_plate_up: float
    t_plate_dn: float
    up: Pole
    dn: Pole
    # coil cross-section; None -> fills the winding window (from the larger pole
    # root radius to the shell, plate to plate)
    coil_r0: float = None
    coil_r1: float = None
    coil_d_up: float = None         # coil top edge, distance above the gap centre
    coil_d_dn: float = None         # coil bottom edge, distance below the gap centre
    mur: float = 4000.0             # linear relative permeability of the iron
    # tracking / field-table region and outer solve box
    r_track: float = None           # tracking radius (<= smallest bore); None -> smallest bore
    margin_z: float = 15e-3         # air beyond each plate inside the solve box [m]
    margin_r: float = 25e-3         # air beyond r_out inside the solve box [m]

    # ------------------------------------------------------------------ derived
    def coil_rect(self):
        r0 = self.coil_r0 if self.coil_r0 is not None else max(self.up.r_root, self.dn.r_root)
        r1 = self.coil_r1 if self.coil_r1 is not None else self.r_out - self.t_shell
        du = self.coil_d_up if self.coil_d_up is not None else self.h_up - self.t_plate_up
        dd = self.coil_d_dn if self.coil_d_dn is not None else self.h_dn - self.t_plate_dn
        return r0, r1, -du, dd

    def bore(self, side):
        """Bore radius (axis -> iron) of the "up" or "dn" pole and plate."""
        q = getattr(self, side)
        return self.r_bore if q.r_bore is None else q.r_bore

    @property
    def r_min(self):
        """Smallest bore radius: the iron's closest approach to the axis."""
        return min(self.bore("up"), self.bore("dn"))

    @property
    def rt(self):
        return self.r_min if self.r_track is None else self.r_track

    @property
    def z_range(self):
        """Absolute z extent of the solve box = extent of the field table."""
        return self.z_c - self.h_up - self.margin_z, self.z_c + self.h_dn + self.margin_z

    def check(self):
        """Raise ValueError if the parameters do not describe a valid lens."""
        err = []
        if not self.r_min > 0:
            err.append("bore radii must be > 0")
        if not 0 < self.rt <= self.r_min:
            err.append("need 0 < r_track <= smallest bore radius")
        for side, p, h, tp in (("up", self.up, self.h_up, self.t_plate_up),
                               ("dn", self.dn, self.h_dn, self.t_plate_dn)):
            if not p.gap > 0:
                err.append(f"{side}: gap must be > 0")
            if not self.bore(side) <= p.r_face:
                err.append(f"{side}: r_face < bore radius")
            if not p.flank:
                err.append(f"{side}: flank needs at least one point (the pole root)")
                continue
            pts = [(p.r_face, p.gap)] + [tuple(q) for q in p.flank]
            for (r0, d0), (r1, d1) in zip(pts[:-1], pts[1:]):
                if r1 < r0 or d1 < d0 or (r1 == r0 and d1 == d0):
                    err.append(f"{side}: flank points must be non-decreasing in r and d: {pts}")
                    break
            if p.d_root > h - tp + 1e-12:
                err.append(f"{side}: pole root d={p.d_root} reaches into the plate (h - t_plate = {h - tp})")
            if p.r_root >= self.r_out - self.t_shell:
                err.append(f"{side}: pole root radius reaches the shell")
        r0, r1, z0, z1 = self.coil_rect()
        if not (r0 >= max(self.up.r_root, self.dn.r_root) - 1e-12 and r1 <= self.r_out - self.t_shell + 1e-12
                and r0 < r1):
            err.append(f"coil radial extent {r0}..{r1} overlaps the iron")
        if not (z0 >= -(self.h_up - self.t_plate_up) - 1e-12 and z1 <= self.h_dn - self.t_plate_dn + 1e-12
                and z0 < z1):
            err.append(f"coil axial extent {z0}..{z1} overlaps the plates")
        if err:
            raise ValueError(f"lens {self.name}: " + "; ".join(err))

    def polygons(self):
        """Iron and coil polygons, (r, z) with z relative to the gap centre.

        Returns {"iron": [poly], "coil": {name: poly}}; a poly is an (n, 2) array.
        """
        self.check()
        rbu, rbd, ro, ts = self.bore("up"), self.bore("dn"), self.r_out, self.t_shell
        zu_in = -(self.h_up - self.t_plate_up)        # inner face of the upper plate
        zd_in = self.h_dn - self.t_plate_dn
        up, dn = self.up, self.dn
        P = [(rbu, -up.gap), (up.r_face, -up.gap)]
        P += [(r, -d) for r, d in up.flank]
        P += [(up.r_root, zu_in), (ro - ts, zu_in), (ro - ts, zd_in), (dn.r_root, zd_in)]
        P += [(r, d) for r, d in reversed(dn.flank)]
        P += [(dn.r_face, dn.gap), (rbd, dn.gap), (rbd, self.h_dn), (ro, self.h_dn),
              (ro, -self.h_up), (rbu, -self.h_up)]
        iron = _dedup(np.array(P, float))
        if _self_intersects(iron):
            raise ValueError(f"lens {self.name}: iron outline intersects itself; check the pole parameters")
        r0, r1, z0, z1 = self.coil_rect()
        coil = np.array([(r0, z0), (r1, z0), (r1, z1), (r0, z1)], float)
        return {"iron": [iron], "coil": {self.name: coil}}

    # ------------------------------------------------------------------ I/O
    def to_dict(self, unit="mm"):
        s = 1e3 if unit == "mm" else 1.0
        d = asdict(self)
        out = {"unit": unit}
        for k, v in d.items():
            if k in ("up", "dn"):
                out[k] = {"gap": v["gap"] * s, "r_face": v["r_face"] * s,
                          "flank": [[r * s, z * s] for r, z in v["flank"]]}
                if v.get("r_bore") is not None:
                    out[k]["r_bore"] = v["r_bore"] * s
            elif isinstance(v, float) and k not in ("mur",):
                out[k] = v * s
            else:
                out[k] = v
        return out

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        s = {"mm": 1e-3, "m": 1.0}[d.pop("unit", "m")]
        kw = {}
        for k, v in d.items():
            if k in ("up", "dn"):
                rb = v.get("r_bore")
                kw[k] = Pole(v["gap"] * s, v["r_face"] * s, [(r * s, z * s) for r, z in v["flank"]],
                             None if rb is None else rb * s)
            elif k in ("name", "mur") or v is None:
                kw[k] = v
            else:
                kw[k] = float(v) * s
        return cls(**kw)

    def save(self, path, unit="mm"):
        json.dump(self.to_dict(unit), open(path, "w"), indent=1)

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.load(open(path)))

    def key(self):
        """Stable string identifying the geometry (for caching); lengths rounded to 1 nm
        so that a mm-JSON round trip gives the same key."""
        def rnd(v):
            if isinstance(v, float):
                return round(v, 9)
            if isinstance(v, (list, tuple)):
                return [rnd(x) for x in v]
            if isinstance(v, dict):
                return {k: rnd(x) for k, x in v.items()}
            return v
        return json.dumps(rnd(self.to_dict("m")), sort_keys=True)


def _self_intersects(P):
    """True if two non-adjacent edges of the closed polygon P touch or cross."""
    n = len(P)
    E = [(P[i], P[(i + 1) % n]) for i in range(n)]

    def orient(a, b, c):
        v = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        return 0 if abs(v) < 1e-18 else (1 if v > 0 else -1)

    def on_seg(a, b, c):
        return min(a[0], b[0]) - 1e-15 <= c[0] <= max(a[0], b[0]) + 1e-15 and \
               min(a[1], b[1]) - 1e-15 <= c[1] <= max(a[1], b[1]) + 1e-15

    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            (a, b), (c, d) = E[i], E[j]
            o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
            if o1 != o2 and o3 != o4:
                return True
            if (o1 == 0 and on_seg(a, b, c)) or (o2 == 0 and on_seg(a, b, d)) or \
               (o3 == 0 and on_seg(c, d, a)) or (o4 == 0 and on_seg(c, d, b)):
                return True
    return False


def _dedup(P, eps=1e-12):
    keep = [0]
    for i in range(1, len(P)):
        if np.hypot(*(P[i] - P[keep[-1]])) > eps:
            keep.append(i)
    if np.hypot(*(P[keep[-1]] - P[0])) <= eps:
        keep.pop()
    return P[keep]


# --------------------------------------------------------------------------
# the lens of parameterization_LENS.pptx
# --------------------------------------------------------------------------
# Vertices of "Freeform 22" and the rectangles, in slide units (EMU), measured
# from the optical axis (x = 9337638) and from the gap centre.
_PPT = dict(
    axis=9337638, r_bore=494852, r_out=6357770, t_shell=441063,
    top=811530, plate_in_top=1198805, plate_in_bot=5659193, bot=6046468,
    gap_up=2905237, gap_dn=3722818, r_face=925158,
    up_flank=[(7853082, 2453416), (7562626, 1696155)],
    dn_flank=[(7820809, 4303731), (7562626, 4975008)],
)


def ppt_lens(scale_r_out=80e-3, name="LENS", z_c=0.0, **over):
    """The slide geometry scaled so that the yoke outer radius is `scale_r_out` [m].

    The slide's only number, "1500 mm", is the arrow from the yoke outside to the
    axis, i.e. r_out; pass scale_r_out=1.5 to take it literally.
    The slide's two poles differ slightly (lower knee 0.99 vs 0.86 slide units
    from the gap centre); that asymmetry is kept as drawn.
    """
    P = _PPT
    s = scale_r_out / P["r_out"]
    zc = 0.5 * (P["gap_up"] + P["gap_dn"])
    r = lambda x: (P["axis"] - x) * s
    up = Pole(gap=(zc - P["gap_up"]) * s, r_face=P["r_face"] * s,
              flank=[(r(x), (zc - y) * s) for x, y in P["up_flank"]])
    dn = Pole(gap=(P["gap_dn"] - zc) * s, r_face=P["r_face"] * s,
              flank=[(r(x), (y - zc) * s) for x, y in P["dn_flank"]])
    kw = dict(name=name, z_c=z_c, r_bore=P["r_bore"] * s, r_out=P["r_out"] * s,
              t_shell=P["t_shell"] * s, h_up=(zc - P["top"]) * s, h_dn=(P["bot"] - zc) * s,
              t_plate_up=(P["plate_in_top"] - P["top"]) * s,
              t_plate_dn=(P["bot"] - P["plate_in_bot"]) * s, up=up, dn=dn)
    kw.update(over)
    return LensParams(**kw)

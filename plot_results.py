"""Summary figure: axis field, beam envelope, specimen dose map, tracking convergence.

    python plot_results.py      (after run_column.py and validate.py)
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from temray import tem200
from temray.source import make_rays

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
SEQ = LinearSegmentedColormap.from_list("seq", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.facecolor": SURF, "figure.facecolor": SURF,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left"})

S = json.load(open("results/summary.json"))
V = json.load(open("results/validation.json"))
P = np.load("results/planes.npz")
tabs = tem200.get_tables()

# envelope run: many monitor planes, rays that fill the C2 aperture
col = tem200.make_column(tabs, z_objective_aperture=S["design"]["z_bfp"])
zs = np.unique(np.concatenate([np.linspace(0.002, 1.498, 500), np.linspace(0.49, 0.53, 81)]))
for i, z in enumerate(zs):
    col.add_monitor(f"e{i}", z)
col.set_excitation(S["excitations"])
rays = make_rays(3000, alpha_core=1.25 * S["design"]["alpha_accept"], core_fraction=1.0, seed=4)
res = col.trace(rays)
done = res.status == 1
rms, edge = [], []
for i in range(len(zs)):
    x, y, *_ = res.at(f"e{i}")
    r = np.hypot(x[done], y[done])
    rms.append(np.sqrt(np.mean(r * r))); edge.append(r.max())
rms, edge = np.array(rms), np.array(edge)

fig, ax = plt.subplots(2, 2, figsize=(12.5, 8.2), gridspec_kw=dict(hspace=0.42, wspace=0.24))

# A: on-axis field ------------------------------------------------------------
a = ax[0, 0]
zz = np.linspace(0, 1.5, 30001)
B = col.axis_B(zz)
a.plot(zz, B, color=BLUE, lw=1.6)
a.set(xlabel="z along the column (m)", ylabel="on-axis B$_z$ (T)", xlim=(0, 1.5), ylim=(0, 0.8),
      title="Lens fields from the NGSolve solves (design excitation)")
for name, z0, dx in (("C1", 0.2, -14), ("C2", 0.3, 14), ("OBJ", tem200.Z_OBJ, 0), ("INT1", 0.7, -20),
                     ("INT2", 0.82, 2), ("PROJ", 0.95, 0)):
    k = np.argmin(np.abs(zz - z0))
    a.annotate(f"{name}\n{S['excitations'][name]:.0f} A-t", (z0, B[max(k - 300, 0):k + 300].max()),
               xytext=(dx, 5), textcoords="offset points", ha="center", fontsize=8, color=INK2)
a.grid(axis="y", color=GRID, lw=0.8)

# B: envelope -----------------------------------------------------------------
a = ax[0, 1]
a.semilogy(zs, edge * 1e6, color=ORANGE, lw=1.6, label="outermost ray")
a.semilogy(zs, rms * 1e6, color=BLUE, lw=1.6, label="rms radius")
a.set(xlabel="z along the column (m)", ylabel="beam radius (µm)", xlim=(0, 1.5), ylim=(3e-3, 3e3),
      title="Beam envelope of the rays that reach the screen")
for name, z0 in (("gun ap.", 0.1), ("C2 ap.", 0.34), ("specimen", 0.5), ("SA ap.", 0.62), ("screen", 1.5)):
    a.axvline(z0, color=GRID, lw=1.0, zorder=0)
    a.text(z0 - 0.006, 4e-3, name, rotation=90, va="bottom", ha="right", fontsize=7.5, color=INK2)
a.grid(axis="y", color=GRID, lw=0.8)
a.legend(frameon=False, loc="lower right", bbox_to_anchor=(0.97, 0.02))

# C: dose map -----------------------------------------------------------------
a = ax[1, 0]
hw = 0.75e-6
H, xe, ye = np.histogram2d(P["xs"] - P["centroid"][0], P["ys"] - P["centroid"][1], bins=60,
                           range=[[-hw, hw]] * 2, weights=P["ws"])
dose = H / (2 * hw / 60) ** 2 * 1e-20
im = a.imshow(dose.T, origin="lower", extent=[-hw * 1e6, hw * 1e6] * 2, cmap=SEQ, vmin=0)
th = np.linspace(0, 2 * np.pi, 200)
R1 = np.sqrt(1 / np.pi)
a.plot(R1 * np.cos(th), R1 * np.sin(th), color=INK, lw=1.0, ls=(0, (4, 3)))
a.text(0, -R1 - 0.05, "1 µm² disc", ha="center", va="top", fontsize=8, color=INK)
a.set(xlabel="x at the specimen (µm)", ylabel="y (µm)",
      title=f"Dose at the specimen, 1 nA × 1 s  (mean {S['dose']['mean_dose_rms_disc']:.1f} e/Å²)")
cb = fig.colorbar(im, ax=a, fraction=0.046, pad=0.03)
cb.set_label("electrons per Å²", color=INK2)
cb.outline.set_visible(False)

# D: tracking convergence -----------------------------------------------------
a = ax[1, 1]
groups = [("smooth", True, True, BLUE, "smooth table, cell-aligned,\nextrapolated (default)"),
          ("smooth", True, False, ORANGE, "same, plain Boris"),
          ("smooth", False, True, AQUA, "steps not aligned to cells"),
          ("fe", True, True, YELLOW, "raw per-triangle FE field")]
for field, land, ex, colr, lab in groups:
    rows = [r for r in V["convergence"] if r["field"] == field and r["land"] == land and r["extrapolate"] == ex]
    st = [r["steps"] for r in rows]; er = [r["err_specimen"] * 1e9 for r in rows]
    a.loglog(st, er, "-o", color=colr, lw=1.6, ms=5, mec=SURF, mew=1.0, label=lab.replace("\n", " "))
a.set(xlabel="accepted steps per ray (whole column)", ylabel="max trajectory error at specimen (nm)",
      xlim=(400, 4000), ylim=(2e-3, 3e3),
      title="Trajectory convergence vs a tol = 1e-14 reference")
a.set_xticks([500, 1000, 2000, 4000]); a.set_xticks([], minor=True)
a.set_xticklabels(["500", "1000", "2000", "4000"])
a.grid(color=GRID, lw=0.8)
a.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)

fig.savefig("results/summary.png", dpi=160, bbox_inches="tight")
print("wrote results/summary.png")

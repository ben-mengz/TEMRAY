# Handoff: temray (200 kV electron optics: lens designer + column ray tracer)

For whoever continues this, human or agent, with no access to the original
sessions. Everything referred to is in this folder.

- **Part A:** the parametric lens model and the browser-based lens designer (2026-11-17).
- **Part B:** the original 1.5 m column tracer and its GPU work (2026-11-13), unchanged except for environment notes.

Agents: `AGENTS.md` has the short operational version (run, test, verify).

---

# Part A: lens designer

## Quick start

```bash
python3 run.py          # Windows: py run.py
```

`run.py` (standard library only, runs under Python ≥ 3.8) does the following:

1. Creates `.venv`. It uses `uv` if installed, which also downloads Python 3.13 if needed; otherwise it uses a Python 3.11–3.13 found on PATH.
2. Installs `requirements.txt` (pinned). Prebuilt wheels exist for macOS arm64, Linux x86_64 and Windows x86_64 (checked by downloading them for Python 3.13). There are none for Intel macOS (numba 0.68.1 / llvmlite 0.50.0) or Linux aarch64 (NGSolve 6.2.2608).
3. Starts `gui/server.py` and opens http://127.0.0.1:8765. The first page load takes ~10 s while numba compiles the tracer.

Options: `--port N`, `--no-open`, `--setup-only`, `--test` (runs the 29 tests), `--no-uv`.
If neither `uv` nor Python 3.11–3.13 is available (e.g. macOS's own `python3` is 3.9), it stops and says what to install.

Tested: macOS 15-class arm64, uv 0.13, Python 3.13, from a fresh copy of this folder.
Also tested: the Docker image (`Dockerfile`, linux/amd64, python:3.13-slim plus the system libraries NGSolve needs) under 1 CPU / 1 GiB. Ready in ~20 s, memory 507 MiB, results identical. Not tested: Windows, and the actual Cloud Run deployment (`deploy/`).

## What the GUI does

| Area | Content |
|---|---|
| Left ① Incident electrons | energy (kV, rms energy spread), N, source plane z, seed; position distribution (uniform disc / Gaussian / single point, size, centre offset x0/y0); direction distribution (parallel / uniform cone / Gaussian, half-angle or σ, mean tilt x′/y′); summary with λ and an x–y / x–x′ preview. **One beam definition, used by every view.** |
| Left ② Lens excitation | NI (A-turns), FE mesh refine |
| Left ③ Detector | output plane: paraxial focus, image of the source plane, end of field region, or custom z |
| Left ④ Trajectory plot | number of fan rays, drift |
| Left ⑤ Results | peak axial Bz, f (paraxial), image focus, Larmor rotation, Ampère check, iron \|B\| (warning above 1.8 T), transmission |
| Left ⑥ Geometry | every lens parameter as a number; add/remove cone knees; mirror lower = upper; reset; JSON import/export |
| Middle "2D section" | iron/coil cross-section with **draggable handles** (re-solve on release); \|B\| map (colour scale: axis peak or whole box); FE mesh; field lines (density control); zoom to the gap; material markers and legend; hover = FE field at the cursor |
| Middle "3D model" | revolved lens (quarter/half cut, closed, iron hidden); traced 3D paths of up to 1000 electrons; detector plane with its hit histogram, **dragged along the axis** or set by slider; quick electron controls; optional \|B\| and field lines on the cut faces (off by default) |
| Right "Trajectories" | fan of rays in the Larmor frame, axis Bz, paraxial focus, source and detector planes |
| Right "Beam distribution (in → out)" | IN and OUT x–y and x–x′ scatter, each electron coloured by its initial radius (or angle); optical-axis lines; centroid, rms and 99 % radius, rms slope, transmission |
| Right "Phase (in → out)" | IN: phase of the incoming wave on the input plane (plane wave, or spherical wave at the field entrance for a point source). OUT: wave aberration W over the pupil relative to the ideal sphere on the paraxial focus / Gaussian image. Maps, profiles with the c₂a²+c₄a⁴+c₆a⁶ fit, and a table with λ, reference point, Cs, defocus, W peak-to-valley/rms |
| Top right "Function input" | live table of every parameter with value, unit and meaning, plus the equivalent Python and JSON |

All blocks in the left panel collapse; the open/closed state is stored in the browser.

## Python API (same model as the GUI)

```python
from temray.lens_model import lens_field
B = lens_field("params/ppt_lens_80mm.json", NI=2000)   # or a dict in mm, or a LensParams
Br, Bz = B(r, z)                 # tesla; r, z in m, z absolute (gap centre at z_c); NaN outside the table
B.axis(z); B.optics(kV=200)      # axial field; focal length, image focus, Larmor rotation
col = B.column()                 # temray Column for 3D tracing

from temray.source import make_beam
rays = make_beam(1000, T_eV=200e3, profile="disc", size=3e-3, angular="parallel", z=B.domain[1])
z_det = B.optics(200)["image_focus_z"]
col = B.column(z_source=B.domain[1], z_end=z_det + 1e-4); col.add_monitor("det", z_det)
x, y, nx, ny, nz, s, ok = col.trace(rays).at("det")

from temray.wavefront import wavefront, probe
w = wavefront(B.table, B.params.name, 2000, 200, "parallel", 100e-6, B.domain[1])   # W(rho), Cs
psi = probe(w, z_det)            # wave on the detector plane (library only, not shown in the GUI); ok=False + reason if unresolvable
```

`temray.lens_model.PARAMS` documents every input (key, unit, default, meaning); a test checks that it covers every field of `LensParams` and `Pole`. The GUI's "Function input" drawer generates this code for the current state.

## Files added for the lens designer

| File | Purpose |
|---|---|
| `run.py` | one-line launcher |
| `temray/lens.py` | `LensParams` + `Pole`: the template. Upper and lower pole independent; cone flank with any number of knees; optional per-pole bore; coil defaults to filling the winding window; JSON in mm; `ppt_lens(scale_r_out)` is the slide geometry |
| `temray/fem.py` | `solve_polygons` (any iron/coil polygons, Netgen/OCC unstructured P2 mesh, same weak form as `fields.py`), `solve_lens` (cached in `cache/lens_<name>_<hash>.npz`); output is a normal `FieldTable` (smooth mode) |
| `temray/lens_model.py` | `lens_field`, `LensField`, `PARAMS` |
| `temray/source.py` | `make_beam` added next to the original `make_rays` |
| `temray/wavefront.py` | `wavefront` (eikonal phase, W, Cs) and `probe` (Debye/Hankel wave on a plane) |
| `gui/server.py`, `gui/index.html`, `gui/view3d.js` | the GUI |
| `run_lens.py` | CLI: `run_lens.py params/X.json --NI 2000 [--as-objective]` (axis field, f, figure; optionally used as OBJ in the example column) |
| `validate_lens.py` | lens-model checks → `results/lens_validation.log` |
| `tests/test_lens.py`, `tests/test_gui.py`, `tests/test_wavefront.py` | 29 tests, ~15 s |
| `params/ppt_lens_80mm.json` | default lens |

## The lens template

The cross-section is in the (r, z) half plane; z runs from the gap centre in the beam direction. Upper ("up") pole = the one the beam meets first.

| Key | Meaning |
|---|---|
| `r_bore` | distance from the optical axis to the iron (both poles unless `up.r_bore` / `dn.r_bore` are given) |
| `r_out`, `t_shell` | yoke outer radius, outer cylinder wall |
| `h_up`, `h_dn`, `t_plate_up`, `t_plate_dn` | gap centre → outer face of each plate; plate thicknesses |
| `up/dn.gap`, `up/dn.r_face` | gap centre → flat pole face; outer radius of that face |
| `up/dn.flank` | `[[r, d], …]` cone vertices (d from the gap centre), last = pole root |
| `coil_r0/r1`, `coil_d_up/dn` | coil rectangle; `null` = fill the winding window |
| `mur`, `r_track`, `margin_z`, `margin_r` | iron μr; tracking radius; air margins of the FE box |
| `name`, `z_c` | coil/excitation name; lens position along the column |

Source: `parameterization_LENS 2.pptx` (one cross-section with double-cone poles). The only number on the slide, "1500 mm", is the yoke outer radius; `ppt_lens(scale_r_out)` takes it as a free scale.

## Model and conventions

- **Field.** A_φ = r·u, B_r = −r u_z, B_z = 2u + r u_r. The weak form is that of Part B. u = 0 on the outer box; natural condition on the axis. Solved for 1 A-turn and scaled linearly with NI.
- **Materials.**

  | Region | This model | Original temray | Slide |
  |---|---|---|---|
  | iron (yoke, plates, poles) | linear, μr = `mur` (default 4000), no B-H | same | blue, unnamed |
  | coil | uniform current density NI/area, μr = 1 | same | orange |
  | bore, gap, window between the poles | air/vacuum, μr = 1 | same | light purple, unnamed → **assumed air** |
  | FE box edge | A_φ = 0 | same | – |

- **Mesh along the axis.** `mesh_settings` adds an axis strip (r < r_track/24) with elements of max(r_track/(32·refine), r_track/96); the bore elements are r_track/(4·refine).
  - Without it, beams much thinner than the bore elements (e.g. 100 µm in 0.8 mm P2 elements) got wrong third-order aberrations: Cs 385 mm instead of 422 mm at refine 2, and 369 mm at refine 1.5. Focusing was unaffected.
  - The cause was found by elimination. A 4× finer spline table, finer z-knots and an exactly even first table cell changed nothing; only smaller elements near the axis did.
  - The floor r_track/96 is there because Netgen cannot mesh ~10 µm strips along a 150 mm axis.
  - Regression test: `test_thin_beam_aberration_matches_wide_beam` (thin vs wide-beam Cs within 2 %; it fails with −12 % without the strip).
- **Tracking.** Same tracer as Part B: relativistic Boris pusher with step doubling and Richardson extrapolation, on the C² spline table (`field_mode="smooth"`).
- **Field lines.** Contours of ψ = r·A_φ at levels ψ_max·(k/N)², N = 40 × density. Near the axis ψ ≈ B r²/2, so the lines are evenly spaced in r there.
- **Beam.** `make_beam` samples position and direction independently. Only a centred parallel beam (plane wave) or an on-axis point source with a cone (spherical wave) is one coherent wavefront. The phase/probe views are refused for any other beam, with the reason shown.
- **Wavefront (`wavefront`).** For an axisymmetric beam with zero canonical angular momentum (Busch's theorem), dφ = k n_u du holds exactly on any plane. Integrating along a traced 801-ray meridional fan gives the phase.
  - W(ρ) = −k∫ε dn_u is the aberration relative to the sphere on the paraxial focus or Gaussian image.
  - A fit c₂a² + c₄a⁴ + c₆a⁶ gives Cs = −4c₄/k (> 0) and the defocus.
- **Detector wave (`probe`, library only).** ψ(r) = ∫ A(a) e^{iχ(a)} J₀(k a r) a da, χ = W(a) + kΔz(√(1−a²) − 1).
  - Stationary phase of this integral reproduces the traced rays, which fixes the signs.
  - Work = N_r·N_a with Δr = λ/(5a). Above the budget (default 6e7) nothing is computed, and the reply gives the largest beam that fits.
  - Example: the default 3 mm beam (93 mrad) would need ~10¹⁶ operations (13 pm fringes over a 0.76 mm spot); it fits up to ~290 µm radius at the paraxial focus.

## Validation (all reproducible: `pytest tests`, `validate_lens.py`)

**Lens model.**
- tem200 OBJ rebuilt from the template vs the structured solver of Part B: axis field differs by 8e-4 of peak (refine 2) → 1.5e-4 (refine 8); focal length 9e-4 → 5e-5; Ampère ∫Bz dz/μ0NI = 0.995.
- Spline table vs FE field: 1.6e-4 of peak for r < r_bore/4, 1.5e-3 for r < r_bore/2. Error is large only at r → r_bore next to the pole-face corners, where the linear-iron field is singular.
- Symmetric parameters → mirror-symmetric axis field to 1e-5.
- Slide lens: focal length changes by 9e-4 from refine 2 to 6.
- 3D tracer vs paraxial model: 3e-8.

**Slide lens at 80 mm, NI 2000 A-t, 200 kV.** Peak axial B 0.185 T, f = 35.0 mm, Larmor rotation 43.4°, iron |B| max 0.6 T.

**GUI and backend.**
- The FE probe at the cursor equals the axis field to 1e-3.
- The trajectory fan follows the ensemble.
- Ensemble paths end exactly on their detector hits.
- At least 6 roughly even field lines cross the bore at the gap centre.
- Invalid geometry is reported, not crashed.

**Wavefront.**
- Point-source incoming phase equals k(√(u²+d²) − d) to 1e-10.
- Fitted defocus from the paraxial focus is < 1 µm (paraxial model agrees with the tracer).
- Cs is independent of fan density and input plane to 1e-3, and changes by 0.25 % from refine 2 to 4.
- Image side: Cs ≈ 422 mm for a parallel beam, the same for 100 µm and 2 mm beams within 0.4 % at refine 2–6 (see "Mesh along the axis"); ≈ 4.0 m for a source at −80 mm imaged at 62 mm.
- Independent cross-check of Cs by longitudinal aberration (axis crossings of straight rays behind the field): 421.6 mm, tracer tolerance 1e-11 vs 1e-13 identical.
- Cs·a³ predicts the edge of a separately traced spot to 10 %.

**Detector wave (library `probe`, tests only).**
- Aberration-free probe: first Airy zero = 3.8317/(k a) to 3e-4.
- 50 %-energy radius of the wave vs 20k–40k traced electrons at Δz = 0, ±0.15–0.5 mm: within 0.3–3 %.

**Bug fixed in Part B code.** `Column.add_monitor` / `add_aperture` / `set_aperture_radius` called after `set_excitation` used to rebuild the coefficient array as zeros, so the next trace ran with no field. `_build` now re-applies the excitation. No original script called them in that order, so Part B results are unaffected. Regression test: `test_monitor_added_after_excitation_keeps_field`.

## Decisions (keep unless there is a reason)

1. One beam definition (block ①) drives every view; there is no separate "beam" for the trajectory fan.
2. Geometry is edited in 2D only. A drag-to-edit 3D version was built and removed at the user's request. The 3D |B| overlay is off by default (user preference) but kept as an option.
3. The default 2D |B| colour scale is "axis peak = max". The "whole box" scale makes the 0.185 T axis field look black next to 0.5 T in the iron, which was mistaken for a bug.
4. Phase and probe are refused rather than approximated when the beam has no single wavefront or the probe is unresolvable.
5. The light-purple slide region is modelled as air (assumption, flagged in the UI).
6. The phase tab shows the pupil view (IN phase, OUT W). A detector-plane wave view (|ψ|², arg ψ) was built and removed from the GUI at the user's request; `temray.wavefront.probe` and its tests remain.

## What is not verified

- **Thin-beam aberrations in Part B's structured solver (`fields.py`): defect present, column results unaffected.** Checked 2026-11-17; scripts and data in `results/near_axis_check/`.
  - Per lens at the design excitations (parallel rays through one lens, longitudinal aberration coefficient C at fixed beam radii, refine 2 vs 4 vs 6):
    - beams ≥ 250 µm: converged (refine 2 within 1 % of refine 6, all six lenses);
    - 125 µm: refine 2 is 1–8 % low; 62 µm: 9–28 % low;
    - ≤ 31 µm: **not convergent**. C changes sign and grows as the mesh is refined (e.g. C2 at 16 µm: 211 / −375 / −990 m⁻¹ at refine 2/4/6, vs 485 m⁻¹ for wide beams).
  - There is no skew and no start-plane effect. Hypothesis, not proven: the near-axis r² curvature comes from differencing nodal values over a cell width, amplifying solution error like 1/h². The robust alternative is the Maxwell series from the axial field, u = B₀/2 − B₀″r²/16 + …
  - **Impact on the validated column results: none measurable.** The full pipeline (design, C2 trim to 1 µm², 50k rays) on refine 2/4/6 tables gives r_rms 0.40027/0.40026/0.40027 µm, dose 62.00/62.00/62.00 e/Å², transmission 0.0356 (±2e-5), convergence 0.3169 mrad. The edge radius r_max moves 0.6165 → 0.6206 µm (0.7 %). C2 moves 0.28 A-t, matching the C2 focus shift (known focal-length sensitivity, handled by the re-trim). The illumination spot is defocus-dominated.
  - **Do not use the Part B tables for aberrations of beams thinner than ~2 bore elements** (~250 µm at refine 2). The lens designer's solver (axis strip) is consistent down to 10 µm (C within ~1.5 % across refine 1.5/2/4).
- No comparison with a real lens or measurement; everything is self-consistency (FE convergence, tracer vs paraxial, wave vs rays).
- Linear iron only: no saturation. Treat iron |B| > ~1.8 T as unphysical.
- One coil per `LensParams`. Lenses sharing a yoke need `solve_polygons` with combined polygons.
- Detector wave: propagation from the reference plane to the detector is treated as field-free (the residual field there is reported: 0.03 % of the peak at the default focus); nominal energy only (no chromatic blur); geometric pupil phase (no diffraction inside the lens).
- The GUI is tested on macOS arm64 and in a Linux x86_64 container. It has not been run on Windows. Intel Macs and Linux ARM are not supported (missing wheels; an earlier "wheels resolve" claim was based on `uv pip compile`, which does not check that files exist).
- `optics.design` (Part B) searches OBJ only in 2500–5500 A-t. A weaker objective from `run_lens.py --as-objective` may need that bracket widened.

## Online deployment

- **Running on the institute cluster (since 2026-11-17).** Slurm job `temray-web` on `sem-icecap1`, partition `cosmic`, no GPU: **http://sem-icecap1.physik.hu-berlin.de:7385/** (HU network / VPN). It follows the `edmore-web` pattern. See `deploy/slurm/README.md` for start/stop/update; the Apptainer image is built from the Dockerfile.
- **Why no GPU.** On icecap1 a request takes ~1.4 s for the FE solve (CPU, NGSolve) and ~2 ms for tracing. A GPU would only help for ≥10⁵–10⁶ rays (Part B benchmarks), far beyond the web limits.
- **Google Cloud Run** (prepared, not used):
`Dockerfile` + `deploy/cloudrun.sh` + `deploy/CLOUDRUN.md`. Cloud Run: 1 vCPU / 1 GiB, scale to zero, max 1 instance. `TEMRAY_PUBLIC=1` caps one request (refine ≤ 3, ≤ 5000 electrons, ≤ 300 paths, ≤ 41 fan rays). The server reads `PORT` (and binds 0.0.0.0 when it is set). The image must be linux/amd64.

## History

- 2026-11-13: GPU work on the original column (Part B).
- 2026-11-17:
  - parametric lens template and unstructured FE solver;
  - GUI with 2D editing, hover probe, function-input drawer, electron ensemble, 3D view with detector, wavefront phase and detector-plane wave;
  - `Column` rebuild bug fixed;
  - one-line launcher, AGENTS.md;
  - detector-plane wave view tried and removed from the GUI (library function kept);
  - thin-beam aberrations corrected by an axis-strip mesh refinement in the lens solver. A first guess (r³ term of the spline table) was tested and ruled out; the table and kernel are unchanged.

---

# Part B: original column tracer (2026-11-13; as written by the original author)

Environment note (2026-11-17): the GUI environment is `requirements.txt`. The GPU environment of this part is now `requirements-gpu.txt`; keep it in a separate venv, because numba-cuda 0.30.4 needs numpy < 2.3. `cache/tables_refine2_stride4.npz` and `results/summary.json` are kept in the package for the scripts below.

### Status

The GPU backend has now run on a real GPU (RTX PRO 500 Blackwell laptop).  It
matches the CPU, and with the mixed-precision path and the persistent-pool
scheduler it is 2.26x faster than the 16-thread CPU on 1M rays.  See
"GPU results" below.  No task is open; "Next steps" lists what could come next.

### Getting started on a new machine

Unzip to a **short path** (e.g. `C:\temray-sim`; long Windows paths break
Numba's DLL loading), then from that folder:

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-gpu.txt
.venv\Scripts\python run_gpu_pool.py --parity 2000 --sweep 20000 --final 20000 --chunks 2 --bps 16
```

On Linux/macOS use `.venv/bin/python`.  Needs an NVIDIA GPU and driver for the
GPU scripts; everything else runs on the CPU (`backend="cpu"`).

No NGSolve is needed for tracing: the solved field tables are in
`cache/tables_refine2_stride4.npz` and the lens excitations in
`results/summary.json`.  Run from this folder (paths are relative).
NGSolve is needed only for `validate.py` or to re-solve the fields.

Scripts for the GPU, in the order they were written:
`run_gpu.py` (float64 parity and chunk sweep), `run_gpu_precision.py` (mixed
vs double precision), `run_gpu_pool.py` (pool scheduler; the current default).

#### What to expect, and what to do if it fails

| Symptom | Likely cause | Action |
|---|---|---|
| "Numba cannot see a CUDA GPU" | NVIDIA driver missing/old, or the CUDA 12 wheels did not install | `python -m numba -s`, look at the CUDA section; update the driver; re-run the pip line |
| `AttributeError: module 'numpy' has no attribute 'row_stack'` | NumPy too new for numba-cuda 0.30.4 | `pip install "numpy<2.3"` (2.2.6 is tested) |
| A handful of rays with a different fate on GPU vs CPU | GPU fuses multiply-adds, so results differ in the last bits; rays within ~1e-12 m of an aperture edge can flip | Fine if it is a few in 20,000 and position differences are < 1e-9 m. Many flips or large differences is a real bug |
| GPU not much faster than CPU | Everything is float64; laptop GPUs are far slower in double than single | Try larger `--chunks`; this is a measurement, not a failure. See "Next steps" |
| Out of memory at 1M rays | About 230 MB of ray state at 1M, so unlikely on 4 GB | Lower `--sizes` |
| `WinError 4551 ... Application Control policy has blocked this file` (llvmlite.dll) | Windows Smart App Control | Turn it off (Windows Security > App & browser control), or use another machine. Cannot be turned back on without a Windows reset |
| `DLL load failed ... The filename or extension is too long` | Folder path too long for Numba's DLLs | Move the folder to a short path and recreate `.venv` there |
| Compile error inside `temray/kernel.py` | Not expected: the kernel was compiled to PTX for `sm_89` with numba-cuda 0.30.4 / CUDA 12.9 without errors | Read the error; the kernel body is `advance()` in `_build()` |

CPU reference on the 2-core build machine: about 7,000 rays/s per core,
13 M Boris pushes/s per core; 200,000 rays in 15.8 s on 2 cores.

### What exists

| File | Purpose |
|---|---|
| `temray/geometry.py` | Magnetic circuits as (r, z) rectangles; structured, material-aligned grid |
| `temray/fields.py` | NGSolve solve (P2 H1, `A_phi = r u`, CG + BDDC), per-element polynomial export |
| `temray/kernel.py` | Boris pusher, step doubling, drifts, apertures; one source for CPU (`njit`) and GPU (`cuda.jit`); `run_cpu`, `run_cuda` |
| `temray/column.py` | Planes, apertures, monitors, `Column.trace(...)`, `TraceResult` |
| `temray/tem200.py` | The example 1.5 m column, table cache |
| `temray/optics.py`, `temray/paraxial.py` | Paraxial design of excitations, C2 trim with the full tracer, paraxial cross-check |
| `temray/source.py` | Stratified weighted rays, dose statistics |
| `run_column.py` | Full run: fields, optics, 200k rays, dose (needs NGSolve only if the cache is missing) |
| `validate.py` | 11 checks, about 4 min; needs NGSolve |
| `run_gpu.py`, `cuda_check.py` | GPU parity and timing |
| `plot_results.py` | `results/summary.png` |
| `results/` | `summary.json`, `validation.log`, `validation.json`, `run.log`, `summary.png`, `planes.npz` |
| `docs/column-tracer.md` | Method, formulation, limits (was `README.md`) |

Environment used for the build: Python 3.13, NGSolve 6.2.2608, Numba 0.68.1,
NumPy 2.5.3, SciPy 1.18.  NGSolve under NumPy 2.2 is untested; if it is a
problem, keep one environment for the field solve and one for the GPU.

### State of the results (CPU, all reproducible with `validate.py`)

Excitations (ampere-turns): C1 1400, C2 1706.0007, OBJ 3801.179, INT1 1700,
INT2 1504.872, PROJ 4000.  C2 aperture radius 50 um.

- Dose: 61.97 e/A^2 mean over 1.007 um^2 for 1 nA x 1 s (6.24e9 electrons).
- Fate of the 1.5 mrad emission cone: 55.7 % gun aperture, 40.7 % C2 aperture,
  3.58 % transmitted.
- Default tolerance (`tol_x=1e-9`): 818 steps per ray, 0.09 nm max error at the
  specimen against a `tol=1e-14` reference; beam rms radius 0.40 um.
- |p| conserved to 4e-15 (plain Boris); renormalised when extrapolating.
- 3D tracer vs independent paraxial model: 8e-6 relative.
- In-field C2 aperture: 14,699 rays stopped, identical to an independent
  monitor-plane prediction.
- CUDA simulator vs CPU on 24 rays: identical fates, step counts and positions.

### Decisions a successor should not undo without reason

1. **Tracking uses the "smooth" table, not the raw per-triangle FE polynomials.**
   The FE field jumps across element edges and a ray crosses a triangle diagonal
   in every cell, which limits any integrator to first order: the raw table is
   still 154 nm off at 2,683 steps per ray.  The smooth table (C2 spline of the
   P2 nodal values of u, 28 coefficients per cell) is the default; the raw one
   is still exported and selectable with `field_mode="fe"`.
2. **Steps land on table cell faces** (`land_on_cells=True`).  Without it the
   error at the same tolerance is about 100x larger.
3. **Richardson extrapolation of the step-doubling pair** (`extrapolate=True`),
   then renormalisation of the direction vector.  4th order; plain Boris at the
   same tolerance is about 600x worse.
4. **`z_stride=4`** for the tracking table: the tracer takes at least one step
   per cell, so this sets the minimum step count independently of the FE mesh.
5. **The specimen is 6 mm above the objective gap centre.**  Imaging from the gap
   centre needed excitations far beyond the linear-iron range.
6. **C2 must be re-trimmed whenever the field tables change.**  The defocused
   spot is extremely sensitive to lens strength (1 A-t in 1706 matters).

### Known limits

- Linear iron (mu_r = 4000), sharp rectangular poles.  OBJ and PROJ exceed 3 T
  at pole corners in this model; real iron saturates.  Needs a nonlinear solve.
- Each circuit sits in its own flux-confining box; the field is zero outside.
  Leak field cut off at the box ends: 3e-5 to 6e-5 of the lens peak.
- Lens focal length still moves 9e-5 between `refine=2` and `refine=3`.
- Magnetic fields only (E = 0).  No scattering, no image formation.
- (Added 2026-11-17.) Aberrations of rays within ~2 bore elements of the axis are wrong and non-convergent in these tables; the column's validated results are insensitive to it. See Part A, "What is not verified".
- GPU driver regroups active rays on the host (reads back int32 status and
  plane index per chunk).

### GPU results (2026-11-13, RTX PRO 500 Blackwell laptop, sm_120, driver 597.13)

Environment: `.venv` in this folder, Python 3.11, NumPy 2.2.6, Numba 0.68.1,
numba-cuda 0.30.4.  Windows notes: Smart App Control blocks `llvmlite.dll`
(had to be switched off), and the project must sit on a short path or Numba's
DLLs hit the Windows path-length limit.

- **Parity, float64 GPU vs CPU (20k rays):** 0 fate flips, 1.7e-16 m at the
  specimen, 3.6e-13 m at the screen.  `results/gpu_bench.json`, `gpu_run.log`.
- **`chunk` is trial steps per launch**, not rays.  Smaller is faster because
  ~96 % of rays stop early at an aperture and only the host regroup removes
  them.  Best: 8 (`results/gpu_bench_small_chunks.json`).  Now the default.
- **Mixed precision** (`precision="mixed"`, default for `backend="cuda"`):
  float32 for the field polynomial in cell-local (xi, eta), the Boris rotation
  increment and the step-size power law; float64 for all state and the
  step-doubling error estimate.  Plain float32 is not usable (tol_n = 1e-8 is
  below float32 resolution; z spans 1.5 m).  Smooth field mode only; "fe"
  falls back to double.
- **Mixed accuracy (20k rays, vs CPU float64):** 0 fate flips, identical
  outcome fractions and beam rms radius; max 5.8e-11 m at the specimen and
  1.2e-7 m at the screen, both *below* the integrator's own error at the default
  tolerance (9.0e-11 m and 2.0e-7 m against a tol=1e-14 run).
  `results/gpu_precision.json`, `run_gpu_precision.py`.
- **Speed, 1M rays:** CPU (16 threads) 7.0 s; GPU double 12.8 s; GPU mixed
  7.1 s.  The laptop GPU ties the CPU; it does not beat it.

### Next steps, in order

1. Done: `run_gpu.py` on the RTX PRO 500.
2. Done: default chunk 8.
3. Done: mixed-precision GPU path, validated (see above).
4. Done: persistent-pool scheduler (`schedule="pool"`, default).  A fixed pool
   of threads pulls rays from a device counter; a finished ray is replaced after
   at most `chunk` trial steps; one int32 read back per launch; launches kept
   short for the Windows watchdog.  Results are bit-identical to the regroup
   driver (double and mixed).  Defaults chunk 2, blocks_per_sm 16, niter 256.
   1M rays: CPU 7.09 s, regroup mixed 7.46 s, **pool mixed 3.13 s (2.26x CPU)**,
   pool double 7.03 s.  `run_gpu_pool.py`, `results/gpu_pool.json`.
   Not yet swept: chunk 1, blocks_per_sm 32, threads per block.
5. Optional physics: B-H curve for the iron; a full-column combined solve if
   stray fields between lenses matter.

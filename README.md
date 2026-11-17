# TEMRAY

Electron optics for 200 kV magnetic round lenses: a parametric lens model with a
finite-element field solve, 3D relativistic electron tracing, and a browser GUI to
design a lens and see what it does to a beam.

![2D section, field and beam distributions](docs/img/gui-2d-distribution.jpg)

## Quick start

```bash
git clone git@github.com:ben-mengz/TEMRAY.git && cd TEMRAY && python3 run.py
```

On Windows the last step is `py run.py`.

- **First run:** creates `.venv`, installs the pinned `requirements.txt` (about 250 MB of wheels, a few minutes), starts the server and opens http://127.0.0.1:8765.
- **Later runs:** start in about 10 s.
- **Python:** uses [uv](https://docs.astral.sh/uv/) if installed, which also downloads a matching Python. Otherwise it needs Python 3.11–3.13; macOS's built-in 3.9 is too old, and `run.py` says so.
- **Platforms (checked by downloading the wheels):** macOS on Apple Silicon, Linux x86_64 and Windows x86_64 have prebuilt wheels for every dependency. The GUI has been run on macOS arm64 and in a Linux x86_64 container. Not supported: Intel Macs (no numba 0.68 wheel) and Linux ARM (no NGSolve wheel).

```bash
python3 run.py --port 8800    # other port
python3 run.py --no-open      # don't open a browser tab
python3 run.py --test         # run the test suite (29 tests, ~20 s)
python3 run.py --setup-only   # only create/update the environment
```

## Run it online

- **HU network / VPN:** it runs as a Slurm job on the institute cluster at http://sem-icecap1.physik.hu-berlin.de:7385/ (see [`deploy/slurm/`](deploy/slurm/README.md)).
- **Elsewhere:** the app runs as one container on Google Cloud Run (scale to zero, free allowance). See [`deploy/CLOUDRUN.md`](deploy/CLOUDRUN.md) and `bash deploy/cloudrun.sh`, or run the container locally:

```bash
docker build --platform linux/amd64 -t temray . && docker run --rm -p 8080:8080 temray     # http://localhost:8080
```

## What it does

You describe a round magnetic lens by its dimensions: bore, gaps, cone-shaped pole pieces (any number of knees), plates, yoke, coil and permeability. TEMRAY then:

1. **Solves the field.** An axisymmetric finite-element solve (NGSolve, P2) for 1 ampere-turn, scaled linearly with the excitation NI.
2. **Traces electrons through it in 3D.** A relativistic Boris pusher with adaptive steps on a smooth spline field table (numba).
3. **Shows the result in the browser:**

| Part of the GUI | Content |
|---|---|
| ① Incident electrons | energy and spread, number, source plane, position distribution (disc / Gaussian / point, offset), direction distribution (parallel / cone / Gaussian, tilt), with a preview |
| ② Lens · ③ Detector | excitation NI and mesh refine; detector at the paraxial focus, the image of the source, or any z |
| 2D section | drag the pole pieces, plates, bore and coil; \|B\| map, FE mesh, field lines, zoom on the gap, materials; hover to read the FE field |
| 3D model | revolved lens cutaway, traced electron paths, a detector plane you drag along the axis, with its hit histogram |
| Trajectories | ray fan in the Larmor frame with the axial field and the paraxial focus |
| Beam distribution | x–y and x–x′ phase space of the beam before and after the lens, each electron colour-coded |
| Phase (in → out) | incoming wavefront phase and the outgoing wave aberration W, with the fitted spherical aberration Cs |
| Function input | every parameter with unit and meaning, plus the equivalent Python call and JSON |

![3D model with detector](docs/img/gui-3d.jpg)

## Use it from Python

```python
from temray.lens_model import lens_field
B = lens_field("params/ppt_lens_80mm.json", NI=2000)   # or a dict (mm) / LensParams
Br, Bz = B(r, z)                 # tesla; r, z in metres (z absolute)
print(B.optics(kV=200))          # focal length, image focus, Larmor rotation
col = B.column()                 # a temray Column: add monitors/apertures, trace rays

from temray.source import make_beam
rays = make_beam(1000, T_eV=200e3, profile="disc", size=3e-3, z=B.domain[1])
```

`temray.lens_model.PARAMS` lists every input with unit and meaning. The GUI's "Function input" drawer generates this code for the current state.

## Repository

| Path | Content |
|---|---|
| `run.py` | one-line launcher |
| `Dockerfile`, `deploy/` | container image; Cloud Run deploy script and guide |
| `gui/` | `server.py` (standard-library HTTP server), `index.html`, `view3d.js` (three.js, from a CDN) |
| `temray/lens.py`, `fem.py`, `lens_model.py` | parametric lens, unstructured FE solver, one-call field function |
| `temray/source.py`, `column.py`, `kernel.py`, `paraxial.py`, `wavefront.py` | beams, 3D tracer (CPU and CUDA), paraxial model, wavefront phase and Cs |
| `temray/geometry.py`, `fields.py`, `tem200.py`, `optics.py` | the original 1.5 m column tracer (structured solver, example column, optics design) |
| `run_lens.py`, `validate_lens.py` | lens model from the command line; validation |
| `run_column.py`, `validate.py`, `run_gpu*.py` | column tracer, its validation and GPU benchmarks |
| `tests/` | pytest suite |
| `params/ppt_lens_80mm.json` | default lens |

## Documentation

- [`HANDOFF.md`](HANDOFF.md): model, conventions, design decisions, validation numbers and what is not verified. Part A is the lens designer, Part B the column tracer.
- [`AGENTS.md`](AGENTS.md): short operating guide for coding agents (run, test, verify, where to change what).
- [`docs/column-tracer.md`](docs/column-tracer.md): method notes of the column tracer (field formulation, smooth field table, integrator, GPU).

## How far it has been checked

All self-consistency checks; there is no comparison with a real instrument yet. The full list and numbers are in HANDOFF.md.

- **Field solver.** The lens template rebuilt as a rectangular lens matches the original structured solver to 8e-4 (refine 2) → 1.5e-4 (refine 8) of the peak field. Ampère's law holds to 0.5 %, and focal lengths converge to ~1e-4.
- **Tracer.** The 3D tracer matches the independent paraxial model to 3e-8.
- **Wavefront and Cs.** The incoming spherical wave matches the analytic one to 1e-10. Cs is independent of beam size, fan density and mesh; an independent check by longitudinal aberration gives 421.6 vs 422 mm.

## Limits

- **Linear iron:** μr = 4000 by default, no saturation; the GUI warns above 1.8 T in the iron.
- **One coil per lens:** lenses sharing a yoke need the lower-level `solve_polygons`.
- **Geometric optics** for the phase: no diffraction and no chromatic blur.
- **Column tables (Part B):** they don't resolve aberrations of beams thinner than ~2 bore elements. The column's own results are unaffected (see HANDOFF).

## License

[Apache License 2.0](LICENSE).

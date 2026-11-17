# AGENTS.md: operating guide for coding agents

Read this first, then `HANDOFF.md` for the physics, the design decisions and
the validation numbers. Everything below has been run as written; if a step
fails, report its output rather than working around it silently.

## What this is

`temray` traces 200 kV electrons through magnetic round lenses.

- **Original part (Part B of HANDOFF.md):** a 1.5 m TEM column ray tracer (CPU/GPU).
- **Newer part:** a parametric lens model plus a browser GUI, the **lens designer**.
  - You give the lens geometry as parameters.
  - An axisymmetric FE solve (NGSolve) gives the field.
  - Electrons are traced through that field in 3D (numba).
  - The GUI shows the field, trajectories, a 3D view, beam distributions and the wavefront phase (IN phase, OUT wave aberration W, Cs).

## Run it (one line)

```bash
python3 run.py          # Windows: py run.py
```

- **First run:** creates `./.venv`, installs `requirements.txt` (uses `uv` if present, else venv + pip; Python 3.11–3.13 needed), starts `gui/server.py` and opens http://127.0.0.1:8765.
- **Later runs:** start in ~10 s (numba compile at start-up).
- **Other forms:**
  - `python3 run.py --port 8800`
  - `python3 run.py --no-open`
  - `python3 run.py --setup-only`
  - `python3 run.py --test` (runs the test suite)
- **No suitable Python:** if `python3` is too old (macOS ships 3.9) and `uv` is missing, run.py prints what to install. Do not change the pins to make an old interpreter work.

Direct use, once `.venv` exists:

```bash
.venv/bin/python gui/server.py --port 8765          # server only
.venv/bin/python -m pytest -q tests                 # 29 tests, ~15 s
.venv/bin/python validate_lens.py                   # lens-model checks, ~1 min -> results/lens_validation.log
.venv/bin/python run_lens.py params/ppt_lens_80mm.json --NI 2000   # CLI: field + optics of one lens
```

(Windows: `.venv\Scripts\python`.)

## Verify a change (do this before saying "done")

1. **Tests:** `.venv/bin/python -m pytest -q tests` must stay green.
2. **Python files under `gui/` or `temray/`:** restart the server, which keeps solves in memory and only reads Python at start-up. HTML/JS changes need only a browser reload.
3. **Smoke test without a browser:**
   ```bash
   curl -s localhost:8765/api/default | head -c 200
   curl -s -X POST localhost:8765/api/simulate -d '{"params": '"$(curl -s localhost:8765/api/default)"', "beam": {"NI": 2000}, "ensemble": {"n": 200}}' | head -c 300
   ```
   The response must start with `{"ok": true`.
4. **UI changes:** look at the page. The 3D tab needs internet, because three.js 0.160 is loaded from cdn.jsdelivr.net.
5. **State what you did not verify.** For example: GPU paths need an NVIDIA GPU, Windows is untested for the GUI, and nothing here is compared with a real instrument.

## Where things are

| Path | What |
|---|---|
| `run.py` | one-line launcher (env setup + server) |
| `Dockerfile`, `deploy/` | container image; `deploy/slurm/` = the running HU-cluster job (`temray-web`, port 7385); `deploy/cloudrun.sh` = Cloud Run |
| `gui/server.py` | stdlib HTTP server. `GET /api/default`, `GET /api/schema`, `POST /api/simulate` (solve + trace + phase), `POST /api/probe` (FE field at a point) |
| `gui/index.html` | the whole UI (plain SVG/canvas/JS, no build step) |
| `gui/view3d.js` | 3D tab (three.js ES module via import map) |
| `temray/lens.py` | `LensParams`, `Pole`: the parametric lens template, JSON I/O (mm) |
| `temray/fem.py` | `solve_lens` / `solve_polygons`: Netgen/OCC mesh + NGSolve solve → `FieldTable` |
| `temray/lens_model.py` | `lens_field(params, NI)`: one-call field function; `PARAMS` = documented list of every input |
| `temray/source.py` | `make_beam` (incident electrons: profile, size, angles, tilt, offset, energy spread) |
| `temray/column.py`, `temray/kernel.py` | 3D tracer (relativistic Boris, step doubling, CPU/GPU) |
| `temray/wavefront.py` | `wavefront` (eikonal phase, W(ρ), Cs; used by the GUI) and `probe` (wave on a detector plane; library + tests only) |
| `temray/paraxial.py` | paraxial transfer matrix and Larmor angle |
| `params/ppt_lens_80mm.json` | default lens (the slide geometry scaled to an 80 mm yoke radius) |
| `tests/` | `test_lens.py`, `test_gui.py`, `test_wavefront.py` |
| `docs/column-tracer.md` | method notes of the original column tracer (field formulation, integrator, GPU) |
| `results/near_axis_check/` | scripts + data of the thin-beam check of the column tables |
| `cache/` | field tables. `tables_refine2_stride4.npz` is the original column; `lens_*.npz` are rebuilt on demand and safe to delete |

## Conventions and invariants

- **Units:** lengths in params JSON and the GUI are mm; inside `temray` everything is SI (m, T, rad, eV).
- **Coordinates:** z along the optical axis, beam travels +z. In the GUI, z is measured from the lens gap centre (`z_c` is ignored there, set to 0). `r` is the radius from the axis.
- **Field:** the FE solve is for 1 ampere-turn and scales linearly with NI. Iron is linear (μr = `mur`, default 4000), so the field is not valid where iron |B| exceeds ~1.8 T (the UI warns).
- **Tracking:** uses the smooth spline table (`field_mode="smooth"`). Do not switch the GUI to `"fe"`; the lens solver does not export it.
- **`Column`:** adding monitors or apertures after `set_excitation` is now safe; `_build` re-applies the excitation. There is a regression test.
- **Phase and probe:** defined only for coherent axisymmetric beams (centred parallel beam, or on-axis point source). Other beams are refused with a reason, not approximated.
- **Axis-strip mesh** (`temray/fem.py`, `mesh_settings`): keep it. Without small elements next to the axis, thin beams get wrong aberrations (Cs −12 %); a regression test guards it. If you change the mesh, re-run `validate_lens.py` and the tests.
- **`probe` budget:** `temray.wavefront.probe` refuses work above `budget` (default 6e7) with a reason and a suggested beam size instead of hanging.
- **Validation numbers:** keep the numbers in HANDOFF.md truthful. If a change moves a validated number, re-run the check and update the text.

## Gotchas

- **Server shows "connecting…" for ~10 s after start:** numba compiles the tracer at the first request.
- **Port in use:** the server says so. Either open the running one or pass `--port`.
- **Windows:** use a short folder path (numba DLL path-length limit) and turn off Smart App Control if it blocks `llvmlite.dll` (see HANDOFF Part B).
- **Platforms:** no wheels for Intel macOS or Linux ARM (checked by downloading). Docker images must be `--platform linux/amd64`. The Docker image needs system libraries (OpenBLAS, libquadmath, X11/GL client libraries) that NGSolve links against; see `Dockerfile`.
- **Public mode:** `TEMRAY_PUBLIC=1` caps request sizes (`gui/server.py: LIMITS`). It is set in the Dockerfile, not locally.
- **GPU scripts (`run_gpu*.py`):** need `requirements-gpu.txt` in a separate venv (numba-cuda needs numpy < 2.3).

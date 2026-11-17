# Column tracer: method notes

The original part of TEMRAY: fast electron-ray transport through a 1.5 m, 200 kV TEM
column (written by the original author, 2026-11-13).  Beam transport only: magnetic
round lenses, drifts and apertures.  No specimen scattering, no image formation.
For the results, GPU work and decisions see `HANDOFF.md`, Part B; the lens designer
is described in `README.md` and `HANDOFF.md`, Part A.

## Commands

```
python run_column.py --rays 200000     # fields (cached), optics, weighted rays, dose
python validate.py                     # all checks, ~4 min on 2 cores
python plot_results.py                 # results/summary.png
python run_gpu.py                      # GPU vs CPU parity + timing (see GPU section)
```

## Pipeline

| Stage | File | What it does |
|---|---|---|
| Geometry | `temray/geometry.py` | A *circuit* = all iron that is magnetically connected + its coils, as (r, z) rectangles. Every rectangle edge becomes a grid line, so the structured triangular mesh is aligned with all material boundaries. Bore region is uniform in r. |
| Field solve | `temray/fields.py` | NGSolve, P2 H1, `A_phi = r u`, CG + BDDC. One solve per coil per circuit (unit ampere-turn); lenses that share iron are in one circuit and are solved together. Excitations are applied by superposition, so changing a lens current needs no re-solve (linear iron). |
| Export | `temray/fields.py` | Per-element polynomial coefficients for `B_r/r` and `B_z` in the bore, two flavours (below). |
| Tracking | `temray/kernel.py` | Relativistic Boris push with step doubling, exact straight lines in field-free gaps, explicit plane intersection for apertures. One source compiled for CPU (`numba.njit`, `prange`) and GPU (`numba.cuda`). |
| Column | `temray/column.py`, `temray/tem200.py` | Planes, apertures, monitors; the 200 kV example column. |
| Optics | `temray/optics.py`, `temray/paraxial.py` | Paraxial design of the excitations, full-tracer trim of C2, independent paraxial cross-check. |
| Dose | `temray/source.py` | Stratified, weighted representative rays; dose map and statistics. |

## Field formulation

`A_phi = r u`, so `B_r = -r u_z` and `B_z = 2u + r u_r`.  Weak form (times mu0):

    ∫ (1/mu_r) [ r³ u_z v_z + r (2u + r u_r)(2v + r v_r) ] dr dz = ∫ mu0 J r² v dr dz

`u = 0` on the outer box, natural condition on the axis.  Nothing is divided by r:
`B_x = x·(B_r/r)`, `B_y = y·(B_r/r)` with `B_r/r = -u_z` stored directly.

## Field lookup — and one deviation from the brief

Two tables are exported for the bore region `r < r_track`:

* **`fe`** — exactly what was asked: 9 coefficients per P2 triangle, equal to the
  NGSolve field to 4e-14.
* **`smooth`** (default for tracking) — 28 coefficients per rectangular cell from the
  C² tensor cubic spline through the P2 nodal values of `u`.

Reason: the FE field is discontinuous across element edges (u is only C⁰), and a
ray crosses a triangle diagonal in every cell.  Through those jumps any
integrator is first order.  Measured on this column, the raw FE table is still
0.15 µm off at the specimen (beam radius 0.4 µm) with 2700 steps per ray, while
the smooth table is at 0.09 nm with 820 steps.  The smooth field is still
divergence-free (it derives from `A_phi`) and differs from the FE field by 1e-4
of peak near the axis, which is below the mesh-convergence error.

Lookup is O(1): radial cell by multiplication, axial cell by a bucket table.
The tables for the whole column are 7 MB.

## Integrator

Per step: drift h/2, Boris rotation with B at the midpoint, drift h/2
(path-length form of `dp/dt = q v × B`; identical to the time-domain relativistic
Boris step to the last bit, see validation §3).  Step doubling gives the error
estimate; the accepted state is the Richardson-extrapolated one (4th order),
renormalised so |p| is conserved.  Steps never cross a table cell face or an
element plane, so inside a step the field is one polynomial.  Rays reaching an
aperture or monitor plane are placed exactly on it.

Controls: `tol_x` (m), `tol_n` (rad), `hmax`, `extrapolate`, `land_on_cells`,
`field_mode`.  Defaults `tol_x=1e-9`, `tol_n=1e-8`.

## GPU

`run_cuda` keeps the field tables, plane tables and all particle arrays
(structure of arrays) on the device.  Rays advance in chunks of `chunk` trial
steps; after each chunk only the int32 status and next-plane arrays are read
back, finished rays are dropped and survivors are sorted by segment so
neighbouring threads run the same branch.  Everything is float64.

Since run on an RTX PRO 500 Blackwell laptop GPU: parity with the CPU, and a
mixed-precision pool scheduler at 2.26x the 16-thread CPU on 1M rays (see
HANDOFF.md, Part B).  What was checked before that, without a GPU:

* the kernel compiles with NVIDIA's compiler (numba-cuda 0.30.4, CUDA 12.9 NVVM)
  to PTX for `sm_89`, the RTX 500 Ada architecture, with no errors and no
  unresolved symbols;
* the same kernel and the chunk/regroup driver, run in the CUDA simulator,
  reproduce the CPU backend bit for bit.

To run it on the GPU:

```
pip install -r requirements-gpu.txt      # separate venv: numba-cuda needs numpy < 2.3
python run_gpu.py
```

`run_gpu.py` needs no NGSolve (it uses the cached tables in `cache/`).  It
prints the device, compares fates and positions against the CPU backend on
20k rays, then times 200k and 1M rays for several chunk sizes and writes
`results/gpu_bench.json`.  numba-cuda 0.30.4 does not import under NumPy 2.5,
hence the pin.  Everything is float64; consumer GPUs are much slower in double
than in single precision, so the speed-up over the CPU is something to measure,
not assume.  Before reducing precision: absolute positions span 1.5 m against
sub-nm beam features, so float32 needs cell-local coordinates first.

## Weighted rays and dose

1 nA × 1 s = 6.24e9 electrons; over 1 µm² that is 62.4 e/Å².  The source is a
Gaussian virtual source with uniform angular intensity in a 1.5 mrad cone and
0.3 eV rms energy spread.  90 % of the rays are sampled inside the small cone
that can pass the C2 aperture, 10 % in the surrounding annulus, each weighted by
its stratum's solid angle, so aperture fractions stay unbiased while almost all
work goes into rays that reach the specimen.  Weights are normalised so the rays
arriving at the specimen carry 6.24e9 electrons.

## Limits of the model

* Iron is linear (`mu_r = 4000`) with sharp rectangular pole pieces.  The
  objective and projector exceed 2 T at pole corners (corner singularity of the
  linear model); real iron saturates there.  A B–H curve needs a nonlinear
  combined solve.
* Each circuit is solved in its own flux-confining box.  The field is exactly
  zero outside it, which is what makes the gaps field-free; the truncated leak
  field at the box ends is 3e-5 to 6e-5 of the lens peak.  Put neighbouring
  lenses in one circuit if their stray fields matter.
* Lens focal lengths are mesh-converged to about 1e-4 to 2e-4 at the default
  refinement (`refine=2`).  The defocused illumination spot is very sensitive
  to that, so C2 must be re-trimmed whenever the field tables change.
* The lens dimensions and the layout are plausible, not those of a real
  instrument.

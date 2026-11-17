# Near-axis (thin-beam) check of the Part B column tables, 2026-11-17

Run from the repository root (refine 4/6 tables are solved into `<dir>` if missing, ~1-2 min each):

    .venv/bin/python results/near_axis_check/fixed_windows.py <dir>      # C per lens at fixed beam radii, refine 2/4/6
    .venv/bin/python results/near_axis_check/column_vs_refine.py <dir>   # run_column pipeline (50k rays) at refine 2/4/6

`thin_vs_wide.py <refine> <cache_dir>` is the first (flawed) version: its thin window scales with
the element size, so it cannot show convergence; kept for the record.
Results: `fixed_windows.json`, `column_vs_refine.json`; summary in HANDOFF.md, Part A, "What is not verified".

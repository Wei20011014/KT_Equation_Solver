# Interactive calculations

Install the notebook extra with `python -m pip install -e ".[notebooks]"`, then
run `python -m jupyterlab` from the repository root. Select the Python environment
in which the project is installed. Start calculations in recompute mode on a
fresh clone; load/replot modes require output from an earlier run.

| Notebook | Purpose |
|---|---|
| `pipi_omnes_global_fit_I.ipynb` | Global Fit I pi-pi S0/P Omnes functions and approximate parameter-error bands |
| `dpi_omnes.ipynb` | D-pi S/P Omnes functions, phase inputs, and D* close-ups |
| `nonstrange_scalar_phase.ipynb` | Nonstrange scalar pion form factor using both supplied Omnes matrix tables |
| `dpi_phases.ipynb` | Standalone reference for D-meson–Goldstone S-wave scattering phases |
| `DPi_Pwave.ipynb` | Standalone D* P-wave amplitude reference; first two code cells are used by tests |

The first two Omnes workflows call the maintained `dpipi` modules. The standalone
phase notebooks preserve their reference formulas and conventions. In particular,
the D* reference notebook masses differ from the common KT masses; see
[the input note](../docs/dpi_pwave_input.txt).

The scalar form-factor notebook reads `../Omnesinput/` when run from this
directory, or `Omnesinput/` from the repository root. Keep both matrix tables in
place. These tables are separate from the scalar Omnes models used by the KT
solver.

Cell outputs are cleared in the repository. Save generated figures and caches to
`output/`, and clear outputs before committing notebook changes. Clearing outputs
does not change the reference code used by the test suite.

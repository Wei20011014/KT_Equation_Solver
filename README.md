# D1 → D π π: KT calculation

Compute twelve subtraction directions once, then reuse their form factors in
coefficient fits. Current results are **finite-regulator benchmarks**: the
physical ε → 0 limit is still unresolved.

## Install and run

Use Python 3.10 or newer. From a terminal:

```bash
git clone https://github.com/Wei20011014/KT_Equation_Solver.git
cd KT_Equation_Solver
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m dpipi --help
python -m unittest discover -s tests
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.
The installation provides NumPy, SciPy, Matplotlib, and the optional `dpipi`
command, equivalent to `python -m dpipi`.

A fresh clone contains source code and input files, **not precomputed bases**.
Compute a finite-regulator basis before plotting or fitting it:

```bash
python -m dpipi solve-basis --output output/new_basis
python -m dpipi plot-form-factors --input output/new_basis/basis.npz \
  --output output/new_basis/form_factor_plots \
  --pdf output/new_basis/form_factors.pdf
```

The solve writes `basis.npz` and `validation.json`. Its default grid and regulator
are demonstration settings, not a converged physical result.
`solve-basis --study` adds grid, angular, phase, contour, and regulator comparisons and performs
several additional solves. Plotting reads the saved basis without solving KT
again. Use `python -m dpipi COMMAND --help` for all options.

## Repository layout

| Location | Contents |
|---|---|
| `dpipi/` | Maintained solver, phase inputs, fitting, workflows, and plotting |
| `dpipi/data/` | Packaged digitized Belle input and provenance |
| `tests/` | Automated numerical and interface checks |
| `notebooks/` | Interactive examples and the D* reference used by the tests |
| `Omnesinput/` | Matrix tables used by the nonstrange scalar-phase notebook |
| `docs/` | Architecture, numerical status, and editable theory notes |
| `output/`, `plots/`, `archive/`, `tmp/` | Local results and historical material; excluded from Git |

Notebook cell outputs, local tool settings, and supplied reference PDFs/text
extractions are also excluded from the published source. Existing local results
are preserved; they are not prerequisites for running the test suite.

## Code map

| Files in `dpipi/` | Task |
|---|---|
| `kinematics.py`, `channels.py`, `crossing.py` | Masses, invariant maps, SVF ordering, isospin conventions |
| `phases/` | ππ and Dπ phases, including the notebook D* model |
| `dispersion.py` | Cauchy integrals and Omnès functions |
| `basis.py` | Contours, hat projections, coupled solve, saved basis evaluation |
| `amplitude.py`, `observables.py` | Charge amplitudes, helicities, spectra, widths |
| `fitting.py`, `experimental_fitting.py` | Cached interference matrices, coefficient likelihood, and experimental-fit helpers |
| `validation.py` | Compare solutions and inspect numerical convergence |
| `workflows/`, `plotting/` | Commands and figures |
| `angular_averages.py` | Reconstruction helpers and reference angular projections |

The calculation flows from **phases → Omnès functions → coupled SVF basis →
form factors → observables → fit**. Changing physics inputs requires a new basis;
changing subtraction coefficients only combines existing columns.
See [architecture.md](docs/architecture.md) for the equations and dependencies.

## Use a saved basis

After the solve above, evaluate its saved form factors from the repository root:

```python
import numpy as np
from dpipi.basis import BasisResult
from dpipi.channels import PARAMETER_NAMES

basis = BasisResult.load("output/new_basis/basis.npz")
c = np.zeros(len(PARAMETER_NAMES), dtype=complex)
c[0] = 1
FA, FB = basis.physical_form_factor_basis(
    np.array([0.12, 0.20]), np.array([4.4, 4.6]),
    process="D10_to_D0_pip_pim", real_mass=True,
)
FA, FB = FA @ c, FB @ c
```

Both form factors use the same coefficients. `real_mass=True` uses real external
kinematics while retaining ε in the saved SVFs; it is not an extrapolation.

For a grid comparison, generate a second basis with the other settings held fixed:

```bash
python -m dpipi solve-basis --grid-size 128 --output output/finer_basis
python -m dpipi compare-bases \
  output/new_basis/basis.npz output/finer_basis/basis.npz \
  --output output/comparison.json
```

A diagnostic toy fit explicitly opts into the finite-regulator calculation:

```bash
python -m dpipi toy-fit --basis output/new_basis/basis.npz \
  --allow-regulated --output output/toy_fit
python -m dpipi toy-fit --cache output/toy_fit/intensity_cache.npz \
  --allow-regulated --output output/toy_repeat
```

The toy fit assumes real coefficients and an ideal detector. Its cached matrices
retain all interference terms; repeating the fit evaluates no KT amplitudes.
Other commands plot SVFs, phases, Omnès functions, convergence, and toy fits.
Source checkouts write default outputs under the checkout; installed packages
use `output/` in the working directory. `DPIPI_OUTPUT_DIR` overrides either
default. Explicit path arguments such as those above are interpreted relative
to the working directory.

`python -m dpipi plot-pipi-omnes` calculates the Global Fit I ππ S0 and P-wave
Omnès functions, with full-range and physical-region plots. Its approximate
68% bands propagate the published parameter errors using independent Gaussian
draws; the unavailable parameter covariance and the fixed high-energy
continuation are not included. Figures, numerical tables, and calculation
details are saved in `output/pipi_omnes_global_fit_I/`, with a three-page PDF
in `output/pdf/pipi_omnes_global_fit_I.pdf`.

For interactive work, install the notebook extra and start Jupyter from the
repository root:

```bash
python -m pip install -e ".[notebooks]"
python -m jupyterlab
```

For a step-by-step Jupyter workflow, open
[`notebooks/pipi_omnes_global_fit_I.ipynb`](notebooks/pipi_omnes_global_fit_I.ipynb).
It includes Chinese instructions, a recompute/load switch, and separate cells
for the full-range, physical-region, phase-input, S0-only, and P-only figures.
Use the recompute mode on a fresh clone. Run the setup and calculation cells
once, then rerun individual plot cells as needed. Notebook outputs go to
`output/pipi_omnes_notebook/`.

For the four Dπ S/P waves with I = 1/2 and 3/2, run
`python -m dpipi plot-dpi-omnes` or open
[`notebooks/dpi_omnes.ipynb`](notebooks/dpi_omnes.ipynb).
The notebook has separate cells for the full-range and physical-region Omnès
plots, phase inputs, prescribed high-energy continuation, D* resonance close-up,
and each individual wave. It reuses the current KT input models and common
masses. These inputs provide central parameters only, so no statistical error
bands are assigned. The I = 3/2 P-wave phase remains the zero-phase assumption.
Figures, numerical CSV tables, and validation are saved in `output/dpi_omnes/`;
the command also exports `output/pdf/dpi_omnes.pdf`. Use `--replot` to redraw the
saved calculation, or set `MODE = "load"` in the notebook.

The exploratory Belle workflow is available as
`python -m dpipi.workflows.belle_fit --help`. Its digitized input and provenance
are packaged under `dpipi/data/belle_2005_fig2/`; pass a newly computed basis
with `--basis`. It assumes fixed digitized background and flat acceptance and
is not a reproduction of the experimental likelihood.

## Notes and numerical status

- [Theory notes](docs/theory/README.md) and [references](docs/references/README.md).
- [Numerical status](docs/numerical_validation.txt): at ε = 0.01 GeV², grid
  128 → 256 still changes some interior amplitudes by 6.6%.
- [D* input](docs/dpi_pwave_input.txt): the common D/pion masses remain provisional;
  the I = 3/2 Dπ P-wave phase is zero.
- The active contours are in `basis.py`. Reference `angular_averages.hat_s/t/u`
  retain known endpoint/pseudothreshold limitations documented in the numerical note.
- Existing local saved bases, PDFs, and historical results remain in their
  original locations. The local `output/kt_basis/` contains earlier constant-π
  benchmarks; `output/kt_basis_dstar/stable_256/` is a historical D* benchmark.
  Neither is distributed by Git.

Use `python -m dpipi` and `dpipi.*` imports. The earlier flat-module solver is
retained in Git history. Local pre-publication backups remain under `archive/`
and are not part of a fresh clone. See [CONTRIBUTING.md](CONTRIBUTING.md) for
development checks and repository conventions.

No open-source license has been selected for this repository.

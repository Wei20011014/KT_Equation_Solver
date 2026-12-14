# How the calculation is divided

The computational task is to turn two-body scattering information and subtraction
coefficients into the three-body decay amplitude for D1 → D π π. The useful split
is between fixed physics inputs, the coupled dispersive calculation, and repeated
coefficient fits. The expensive dispersive calculation is reused during a fit.

```mermaid
flowchart TD
    A[Masses, SVF conventions, crossing matrices] --> C[Angular geometry and projectors]
    A --> D[Dispersive basis system]
    B[Two-body phase shifts] --> O[Omnes and Cauchy evaluators]
    O --> D
    C --> D
    D --> S[Saved responses to subtraction coefficients]
    S --> R[Charge amplitudes and helicities]
    R --> V[Spectra and decay distributions]
    R --> F[Cached interference matrices]
    F --> L[Coefficient-only likelihood]
    T[Validation] -.-> O
    T -.-> C
    T -.-> D
    T -.-> R
    T -.-> L
```

The arrows show required inputs. Validation checks every stage; it is not a
replacement for solving the equations. Inside the dispersive system, SVFs produce
crossed-channel hats and the hats feed back into the SVF dispersion relations.

## 1. Fix conventions and kinematics

| Module | Responsibility | Used by |
|---|---|---|
| `dpipi/kinematics.py` | Masses, thresholds, invariant maps, square-root branches | Angular integration, phase space, amplitudes |
| `dpipi/channels.py` | Nine-SVF ordering, individual subtraction orders, retained coefficient ordering | Solver, archives, fitting |
| `dpipi/crossing.py` | Isospin labels and the six channel-crossing matrices | Active solver, amplitude reconstruction, historical projectors |

These conventions must be shared. For example, a different ordering of the two
Dπ isospins would change the crossing contraction even if each separate function
were evaluated correctly. The t and u channels share the same Dπ SVFs through
Bose symmetry; they do not introduce two independent sets of fit functions.

The solver stores nine SVFs and twelve retained subtraction directions in its
current convention. The n = 2 subtraction convention for the complete form
factors does not mean that every redefined SVF has two Omnes subtractions;
`channels.ORDERS` records the individual orders. A stored coefficient direction
is not automatically an experimentally measurable parameter.

## 2. Supply two-body scattering information

`dpipi/phases/pipi.py`, `dpi.py`, and `dpi_pwave.py` supply the phase shifts.
`phases/omnes_inputs.py` tabulates them, resolves the narrow D* structure, and
records the chosen tails and input provenance.

`dpipi/dispersion.py` then provides two reusable operations:

- evaluate Omnes functions at complex arguments and on either cut rim;
- integrate tabulated driving densities with the Cauchy kernel analytically,
  using linear or natural-cubic interpolation of the density.

This module contains general integration machinery. It does not decide which
crossed channel contributes to a particular hat. The phase-shift models and the
SVF evaluation routines are separate because phase-input changes should not
require rewriting angular geometry or fitting code.

## 3. Compute crossed-channel angular averages

In the active solver, `BasisSystem.geometry()` maps a direct invariant and an
angle into a crossed invariant and constructs a contour avoiding that source's
unitarity cut. It continues the parent mass squared by +i epsilon and includes
the complex integration Jacobian.

`_source_factors()` reconstructs the contribution of one source SVF to F_A and
F_B. `_node_projectors()` supplies the target S/P-wave projection weights.
`angular_rows()` combines those pieces with the crossing matrices.

The appendix writes the same operation as combinations of angular moments
`<z^n H>`, through n = 4. The production code applies the polynomial weights at
quadrature nodes directly. The pi-pi and D-pi sources in one hat require separate
contours, and the lower-rim SVF value is obtained from its analytic representation.

There are two implementations with different roles:

- `dpipi/basis.py`: active, finite-epsilon polynomial projectors and contours.
- `dpipi/angular_averages.py`: older real-axis hat helpers plus reconstruction
  helpers still used by `amplitude.py`. It re-exports the shared crossing matrices
  for compatibility. The active basis solver does not call its `hat_s/t/u` paths.

The older hats have known endpoint and pseudothreshold issues. Their diagnostic
is `docs/theory/angular_averages/audit_legacy_contours.py`; see
[numerical_validation.txt](numerical_validation.txt). They are not an alternative
production implementation to substitute silently into the active solver.

## 4. Solve the coupled dispersion relations once per input model

`dpipi/basis.py` joins the analytic SVF evaluator to the crossed-channel
projectors. Its unknowns are samples of the hats, not a spline of the SVFs
continued into the complex plane.

At fixed masses, phases, cutoffs, subtraction convention, epsilon, and numerical
resolution, the discretized problem is linear:

```text
hat samples = kernel × hat samples + source × subtraction coefficients
```

The solver factorizes `identity - kernel` and solves for each of the twelve
retained coefficient directions. This produces a basis of complete coupled
solutions: each column includes feedback between pi-pi and both D-pi isospins.
It is not a collection of isolated resonances fitted independently.

`BasisResult` stores the hats, grids, settings, phase information, source hashes,
and diagnostics. It evaluates the resulting SVFs by their dispersion relations.
Changing masses or phases generally requires recalculating this basis. Changing
only the subtraction coefficients uses a linear combination of saved columns.

## 5. Reconstruct observable amplitudes

`BasisResult` exposes the complex SVF and form-factor basis.
`dpipi/amplitude.py` supplies the charge-channel matrix and helicity amplitudes.
`dpipi/observables.py` supplies phase space, polarization sums, spectra, and widths.

This stage recombines the single-variable pieces into F_A(s,t,u) and F_B(s,t,u),
then into the amplitude for each of the six charge channels. Bose symmetry and
crossing can be checked here on the reconstructed amplitude.

The diagnostic option `real_mass=True` uses real external decay kinematics but
retains finite epsilon in the saved SVFs. It is not an epsilon extrapolation.

## 6. Fit coefficients without repeatedly solving KT

`dpipi/fitting.py` caches the interference matrix for each integration bin. If
`c` is the common vector of subtraction coefficients, a bin intensity is
`c† G_bin c`. Every interference term is retained. Subsequent likelihood calls
use matrix contractions rather than another dispersive solve.

`workflows/toy_fit.py` builds this cache and tests numerical closure. Its current
workflow assumes real coefficients, an ideal unpolarized detector sample, and a
fixed overall shape normalization. It does not implement an experimental model
of acceptance, resolution, backgrounds, or complex-coefficient inference.

## 7. Validate the interfaces and the numerical limit

`tests/` checks algebraic conventions, Cauchy and Omnes evaluation, contour
orientation, source reconstruction, archive compatibility, and fitting behavior.
`dpipi/validation.py` compares saved solutions and probes equations between
collocation nodes. The exact derivation checks live with their TeX sources in
`docs/theory/`.

The physical result requires independent control of angular resolution, phase
tabulation, dispersion-grid resolution, and epsilon reduction. A tiny linear
system residual checks the discretized equation only. Current saved results are
finite-regulator benchmarks; near-pseudothreshold interpolation/cancellation
still needs work before experimental fitting. See the measured status in
[numerical_validation.txt](numerical_validation.txt).

## Commands, outputs, and historical material

`dpipi/__main__.py` dispatches `python -m dpipi COMMAND`. `workflows/` assembles
calculations and comparisons; `plotting/` creates figures. Neither layer defines
new physics conventions. Plotting generally loads saved solutions rather than
resolving KT; `plot-omnes` is explicitly an Omnes calculation and plot command.

| Location | Contents |
|---|---|
| `dpipi/` | Maintained numerical implementation |
| `tests/` | Automated numerical and interface checks |
| `dpipi/data/` | Packaged digitized Belle input and provenance |
| `docs/theory/` | Editable notes, component TeX, builders, and derivation checks |
| `docs/references/README.md` | Index of supplied reference material, which remains local |
| `notebooks/` | Interactive workflows; `DPi_Pwave.ipynb` supplies a test reference |
| `Omnesinput/` | Matrix inputs for the nonstrange scalar-phase notebook |

Generated bases, fit caches, figures, PDFs, and presentations belong in local
`output/` or `plots/` directories and are excluded from Git. In the original
research checkout, `output/kt_basis_dstar/` contains D* benchmarks and
`output/kt_basis/` contains earlier constant-pi benchmarks. A fresh clone has
neither; run `solve-basis` before commands that consume an archive, and pass its
path with `--basis` or `--input` as appropriate. The root README gives a complete
solve/plot example.

Use `python -m dpipi` and `dpipi.*` imports. The old flat-module solver is retained
in Git history. Pre-publication local source backups and organization records
remain under `archive/`, which is excluded from Git. This includes the obsolete
iterative solver and the six former root wrappers. Angular projections now share
common channel helpers, and comparison functions live in `validation.py`.

# Supplied Omnes matrix tables

These two supplied input tables are used by
[`notebooks/nonstrange_scalar_phase.ipynb`](../notebooks/nonstrange_scalar_phase.ipynb):

- `OmnesMatrix_Johanna.dat`
- `OmnesMatrix_Stefan.dat`

The notebook reads the first five whitespace-separated columns as:

| Column | Quantity |
|---|---|
| 1 | sqrt(s), in GeV |
| 2 | Re Omega_11 |
| 3 | Im Omega_11 |
| 4 | Re Omega_12 |
| 5 | Im Omega_12 |

The remaining columns are retained unchanged. File names preserve the supplied
labels; the code base does not provide complete bibliographic provenance for
each table. The notebook records the scalar form-factor construction and its
normalization choices.

These are input data, so they are versioned. They are separate from the scalar
Omnes functions calculated by `dpipi/dispersion.py` for the KT workflow. Repository
organization does not alter either table or the physics formulas.

# Theory notes and derivation checks

Editable scientific sources belong here. Final generated PDFs remain in the
local `output/pdf/` directory and are not included in Git. These sources are a
local snapshot; publishing them does not synchronize changes with Overleaf.

| Topic | Editable source | Local generated PDF |
|---|---|---|
| Jiwei draft, explicit hats and contour strategy | [angular_averages/Jiwei_Draft.tex](angular_averages/Jiwei_Draft.tex) | `output/pdf/Jiwei_Draft.pdf` |
| Detailed reconstruction derivation | [reconstruction/dpipi_appendix_c_derivation.tex](reconstruction/dpipi_appendix_c_derivation.tex) | `output/pdf/dpipi_appendix_c_derivation.pdf` |
| Polynomial decomposition ambiguity | [decomposition_ambiguity/dpipi_decomposition_ambiguity.tex](decomposition_ambiguity/dpipi_decomposition_ambiguity.tex) | `output/pdf/dpipi_decomposition_ambiguity.pdf` |
| Earlier n = 2 derivation note | [reconstruction_n2](reconstruction_n2) | `output/pdf/dpipi_reconstruction_n2_derivation.pdf` |

The `Dpipi.tex`, `Dpipi_revised.tex`, and `KT_numerical_strategy.tex` files
in this directory are distinct earlier notes retained for provenance.
`revision_*` directories inside the derivations are historical authoring inputs
or checkpoints. Do not delete them merely because their names say "revision":
the current Jiwei assembler reads a preserved live-source baseline from one.

## Angular-average note

The maintained inputs are `s_hats_simple.tex`, `d_hats_simple.tex`,
`contours_simple.tex`, the two contour figures, and the preserved live-source
baseline. To assemble the already reviewed note, run from the repository root:

```bash
python docs/theory/angular_averages/assemble_simple_draft.py
```

This rebuilds the local snapshot and does not upload anything to Overleaf.
`assemble_draft.py`, `rewrite_s_hats_simple.py`, and `simplify_contours.py`
record earlier authoring transformations; they are not the current build entry
point. In particular, do not run all authoring scripts as a batch.

The direct formula checks use SymPy in addition to the package dependencies:

```bash
python -m pip install sympy
```

Run these from the repository root:

```bash
python docs/theory/angular_averages/check_s_hats_actual_tex.py
python docs/theory/angular_averages/check_d_hats_simple.py
python docs/theory/angular_averages/check_s_hats_numeric.py
python docs/theory/angular_averages/check_d_hats_numeric.py
```

`check_contour_log_primitive.py` checks analytic continuation with a logarithmic
cut test function. `audit_legacy_contours.py` reproduces known defects of the
older real-axis helper API; it is a diagnostic report, not a passing production
acceptance test. Its findings are described in
[numerical_validation.txt](../numerical_validation.txt).

## Other derivations

Each detailed derivation includes `BUILD.txt`, component TeX, an assembler,
and checks. The two reconstruction audits can be run from any working directory:

```bash
python docs/theory/reconstruction/checks/audit_crossing.py
python docs/theory/reconstruction/checks/audit_kernel_matching.py
```

Verification JSON and text records document the earlier checks. Referenced
LaTeX build logs and generated PDFs may exist only in the original local checkout.
Authoring Python scripts require the packages they import; the historical
ReportLab note builder additionally needs ReportLab, pypdf, and Matplotlib.

Supplied reference PDFs and extracted passages remain local and are indexed in
[../references](../references/README.md). They are not required by the solver
tests or the four direct formula checks listed above.

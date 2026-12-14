# Working on the KT solver

Install Python 3.10 or newer and run `python -m pip install -e .` from the
repository root. Before submitting a code change, run:

```bash
python -m unittest discover -s tests -v
python -m dpipi --help
```

The tests build their own small numerical fixtures. They do not require saved
bases or fit output. Keep `notebooks/DPi_Pwave.ipynb`: its first two code cells
supply an independent D* amplitude reference used by the test suite.

## Source and results

- Keep reusable calculations in `dpipi/`, command orchestration in
  `dpipi/workflows/`, and figure generation in `dpipi/plotting/`.
- Put numerical and interface checks in `tests/`. Changes to physics conventions
  should include an independent algebraic or numerical check.
- Keep notebook source, clear cell outputs before committing, and write generated
  results to `output/`.
- Keep generated bases, caches, plots, local settings, supplied reference PDFs,
  and historical backups out of Git. Do not remove local data merely because it
  is ignored.
- Document changes to masses, phases, subtraction conventions, or contour
  prescriptions. Such changes require recalculating the affected basis.

A passing test suite checks the implementation; it does not establish the
physical regulator limit. Preserve the finite-regulator qualification in reports
until independent resolution and epsilon studies support changing it.

The theory directory includes historical authoring scripts. Follow its README
and each derivation's build instructions; do not run every script as a batch.

No open-source license has been selected. Do not add a license without the
project owner's choice.

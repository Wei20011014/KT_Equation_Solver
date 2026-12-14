# Belle 2005, Figure 2: digitized experimental distributions

Source: Belle Collaboration, *Observation of the D1(2420) -> D pi+ pi-
Decays*, Phys. Rev. Lett. **94**, 221805 (2005),
[DOI](https://doi.org/10.1103/PhysRevLett.94.221805).
The published PDF, obtained from
[UCL Discovery](https://discovery.ucl.ac.uk/id/eprint/1308467/1/1308467.pdf),
is the source for this transcription. Figure 2 is on PDF page 5. The
published PDF and generated validation images are not packaged here.
Extraction date: 2026-12-02.

## Data

| File | Observable and channel | Binning | Sum of selected counts |
| --- | --- | --- | --- |
| `fig2_left_m_pipi.csv` | M(pi+ pi-) in B- -> D1^0 pi_B-, D1^0 -> D0 pi+ pi- | 15 bins, 0.25-0.55 GeV/c^2, width 0.02 GeV/c^2 | 169 |
| `fig2_right_cos_theta.csv` | cos(Theta(pi_B- D+)) in Bbar0 -> D1+ pi_B-, D1+ -> D+ pi+ pi- | 20 bins, -1 to 1, width 0.1 | 192 |

Charge-conjugate channels are included in the paper. These are different
charge samples, not two projections of the same event sample. The sums above
are signal-region counts including background, not the fitted signal yields
in Table I.

`fig2_data.json` contains the same rows plus units, source hash, selections,
axis calibrations, original vector coordinates and provenance.
The packaged CSV and JSON files preserve the original extraction unchanged.
The left-panel CSV is the default input to `dpipi.workflows.belle_fit`; the
right-panel CSV is included for provenance and is not fitted by that workflow.

### Column definitions

- `bin_index`: one-based bin index.
- `bin_low`, `bin_high`, `x_center`: mass in GeV/c^2 for the left panel;
  dimensionless cosine for the right panel. These are nominal bin positions
  inferred from the printed bin widths and vector positions.
- `count`: integer event count inferred by rounding the plotted ordinate;
  the unrounded extraction is also retained in `count_digitized`.
- `error_minus_digitized`, `error_plus_digitized`: distances from the marker
  center to the published error-bar endpoints, in events. Empty values mean
  unavailable, not zero uncertainty.
- `error_plus_visible_extent`: visible upper segment length, including any
  clipped segment. Do not use this as a full error when clipping is flagged.
- `upper_error_clipped`: 1 if the upper error bar stops at the figure frame.
- `background_expected_digitized`: height of the hatched expected-background
  histogram, in events per bin; it is not an original sideband count.
- `quality_flag`: `complete`, `upper_error_clipped`, or
  `zero_count_no_visible_error`.

The upper errors at m(pi pi) = 0.46 GeV/c^2 (24 events) and cos(Theta) = 0.85
(20 events) are clipped. Their full upper errors are left empty. The first
two mass bins have zero-count horizontal marks and no visible error bars;
both error columns are left empty. No missing uncertainty was synthesized.

The caption does not specify the error-bar construction or confidence level.
The visible, non-clipped bars numerically agree with sqrt(N) to approximately
0.022 events, which is an inference from the drawing, not an explicit statement
by Belle. Small upper/lower differences are consistent with vector-coordinate
quantization and should not be interpreted as physical error asymmetry.

## Extraction and verification

The original extraction script read the published PDF vector paths using
pdfplumber. It
fits linear coordinate transformations to all major axis ticks, identifies
filled black data markers and their two vertical error segments, and reads
the horizontal outlines of the hatched background. Zero-count bins are
identified from their baseline strokes. The source PDF is not modified.

Each count is within 0.018 events of an integer before rounding. A separate
extraction of arXiv hep-ex/0410091v1 reproduced all 35 integer counts and both
clipped-error locations. The published version remains the
authoritative source for selections and interpretation.

A further independent extraction of the arXiv background paths agreed with
every published-PDF background bin to within 0.00034 events. This verifies
the transcription; it does not supply the missing experimental background
uncertainties.

The validation image transforms the final nominal bin centers and rounded
counts back onto the rendered original. Green denotes extracted points and
visible errors; blue denotes background bin tops; orange triangles identify
clipped upper errors. Both panels were inspected visually.

Extra decimal places in the machine-readable files preserve extraction
reproducibility. They are not experimental precision or a quantified
digitization uncertainty. Axis calibration errors are shared between points;
no independent per-bin extraction-error model is asserted.

The extraction script, source PDFs, and validation images remain research
artifacts outside this package. The JSON retains source hashes, vector
coordinates, and calibration information for auditing the packaged data.
Loading these inputs requires only the normal package dependencies.

## Interpretation for the KT calculation

The plotted points contain background and are not documented as unfolded or
efficiency-corrected. The model histograms in the paper have the expected
background added. The paper describes a simultaneous signal-region and
sideband likelihood using Poisson-like bin probabilities; it does not supply
per-bin background errors, a covariance matrix or the efficiency map.
Consequently, a background-subtracted curve made from these numbers would
not by itself have a justified uncertainty model. Keep counts and expected
background separately when constructing a later fit.

The dynamics distributions require 5.273 < Mbc < 5.285 GeV/c^2,
|Delta E| < 25 MeV and |M(D pi pi)-M(D1)| < 25 MeV/c^2. The Delta E sideband
is 25 < |Delta E| < 50 MeV with the same Mbc window. The D* veto requires
| (m(D pi)-m(D)) - (m(D*)_PDG-m(D)_PDG) | > 6 MeV/c^2 for the relevant
combination. The reconstructed parent-mass estimator is
m(D pi pi)-m(D)+m(D)_PDG. Additional detector, particle-identification and
continuum selections are given in the paper. The 2.5 +/- 0.6 MeV/c^2
resolution quoted there concerns the parent M(D pi pi), not M(pi pi).

For the left panel, use the physical neutral charge amplitude and integrate
the predicted spectrum over the printed mass-bin edges. With c=1 and
s=m(pi pi)^2, dGamma/dm = 2m dGamma/ds. Bins straddling a kinematic boundary
require integration only over physical support. The D* veto, acceptance,
parent-mass window and normalization must be addressed before quantitative
comparison to the experimental counts.

For the right panel, Theta is the angle between the bachelor pion from the
B decay and the D meson, in the D1 rest frame. This is not the internal
dipion-frame angle `z_s` in `dpipi/kinematics.py`. The existing
`dpipi/observables.py` spin-averaged dGamma/(ds dz_s) is therefore not a
prediction for this panel. In B(0) -> D1(1) pi(0), angular momentum fixes
D1 helicity zero along the production axis; the angular projection requires
that production polarization plus the appropriate orientation integration
and acceptance. No theoretical fit has been performed in this extraction.

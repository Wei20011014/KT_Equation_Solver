"""Plot saved upper-rim SVFs over physical and full dispersion ranges.

Overview and individual basis pages use the stored Cauchy representations.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from dpipi.paths import OUTPUT_DIR

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/dpipi-plot-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np

from dpipi.basis import BasisResult, PARAMETERS, PARAMETER_NAMES, WAVES
from dpipi import kinematics as kin
from dpipi.plotting.style import LABELS, coefficient_label, setup_style, REAL_COLOR, IMAG_COLOR


def plot_grid(basis, family, physical, samples):
    wave = 0 if family == "s" else 3
    stored = basis.system.grids[wave]
    threshold = kin.s_threshold if family == "s" else kin.t_threshold
    decay_end = kin.s_decay_max if family == "s" else kin.t_decay_max
    high = decay_end if physical else stored[-1]
    regular = np.linspace(stored[0], high, samples)
    # Resolve the threshold pole without evaluating exactly at threshold.
    near_threshold = threshold+np.geomspace(stored[0]-threshold,
                                            min(.05, high-threshold), 70)
    knots = stored[(stored >= stored[0]) & (stored <= high)]
    points = np.unique(np.r_[regular, near_threshold, knots, decay_end])
    return points[(points >= stored[0]) & (points <= high)]


def evaluate_curves(basis, physical, samples):
    grids = [plot_grid(basis, f, physical, samples) for f in ("s", "D")]
    values = []
    for wave in range(9):
        grid = grids[int(wave >= 3)]
        chunks = [basis.evaluate(wave, grid[start:start+128], side=1)
                  for start in range(0, len(grid), 128)]
        values.append(np.concatenate(chunks))
        if not np.all(np.isfinite(values[-1])):
            raise RuntimeError(f"Non-finite plotted values for {WAVES[wave]}.")
    return grids, values


def draw_panel(ax, wave, x, y, physical):
    threshold = kin.s_threshold if wave < 3 else kin.t_threshold
    decay_end = kin.s_decay_max if wave < 3 else kin.t_decay_max
    cutoff = kin.s_decay_max if physical and wave < 3 else (
        kin.t_decay_max if physical else x[-1])
    if not physical:
        ax.axvspan(threshold, decay_end, color="#e2e8ef", alpha=.8, zorder=0)
        ax.axvline(decay_end, color="#687481", lw=.85, ls=":", zorder=1)
    ax.axhline(0, color="#89929b", lw=.5, zorder=1)
    ax.plot(x, y.real, color=REAL_COLOR, lw=1.55, label="Real part", zorder=3)
    ax.plot(x, y.imag, color=IMAG_COLOR, lw=1.45, ls=(0, (5, 3)), label="Imaginary part", zorder=4)
    # Keep the full dynamic range of the D-pi P waves without clipping.
    pole_panel = wave in (4, 5) and np.max(abs(y)) > 1.e-12
    if pole_panel:
        ax.set_yscale("symlog", linthresh=1., linscale=1.)
        ax.text(.97, .76, "symlog; linear for |y| < 1", transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color="#525c66",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85, "pad": 2})
    else:
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_powerlimits((-3, 4))
        formatter.set_useOffset(False)
        ax.yaxis.set_major_formatter(formatter)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    if np.max(abs(y)) < 1.e-12:
        ax.set_ylim(-.05, .05)
        ax.text(.5, .65, "Zero in this basis / input", transform=ax.transAxes,
                ha="center", color="#616b75", fontsize=9)
    ax.set_xlim(threshold, cutoff)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_xlabel(r"$s\;[\mathrm{GeV}^2]$" if wave < 3 else r"$x=t\ \mathrm{or}\ u\;[\mathrm{GeV}^2]$")
    ax.set_ylabel("SVF value")
    ax.grid(True, which="major", zorder=0)
    ax.margins(y=.10)


def header(fig, title, subtitle, epsilon, physical):
    fig.suptitle(title, fontsize=17, y=.982, fontweight="medium")
    fig.text(.5, .911, subtitle, ha="center", fontsize=10.5)
    handles = [Line2D([0], [0], color=REAL_COLOR, lw=1.8, label="Real part"),
               Line2D([0], [0], color=IMAG_COLOR, lw=1.8, ls="--", label="Imaginary part")]
    if not physical:
        handles += [Patch(facecolor="#e2e8ef", label="Physical decay range")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .897),
               frameon=False, ncol=len(handles), fontsize=10)
    fig.text(.5, .043,
             rf"$M_{{D_1}}^2\to M_{{D_1}}^2+i\epsilon$,  $\epsilon={epsilon:g}\,\mathrm{{GeV}}^2$"
             "  |  Regulated benchmark; regulator convergence pending", ha="center", fontsize=9)
    fig.text(.5, .019,
             r"$P_i(x)=\sum_p c_{i,p}(x/M_{D_1}^2)^p$; all unlisted coefficients are zero."
             "  Independent panel scales; threshold endpoints excluded.", ha="center", fontsize=8)


def overview(basis, grids, values, physical):
    fig, axes = plt.subplots(4, 3, figsize=(12, 13.6))
    fig.subplots_adjust(left=.085, right=.975, bottom=.10, top=.83, hspace=.62, wspace=.30)
    for alpha, ax in enumerate(axes.flat):
        wave, _ = PARAMETERS[alpha]
        draw_panel(ax, wave, grids[int(wave >= 3)], values[wave][:, alpha], physical)
        ax.set_title(rf"{alpha+1:02d}   ${coefficient_label(alpha)}$", pad=10)
    header(fig, "KT basis solutions: directly driven SVFs",
           ("Physical decay region" if physical else "Full computed dispersion range")
           + "  |  Each panel shows the SVF whose subtraction coefficient is set to one",
           basis.system.settings.epsilon, physical)
    return fig


def basis_page(basis, alpha, grids, values, physical):
    fig, axes = plt.subplots(3, 3, figsize=(12, 10.7))
    fig.subplots_adjust(left=.085, right=.975, bottom=.12, top=.81, hspace=.72, wspace=.30)
    for wave, ax in enumerate(axes.flat):
        draw_panel(ax, wave, grids[int(wave >= 3)], values[wave][:, alpha], physical)
        ax.set_title(rf"${LABELS[wave]}$", pad=9)
    header(fig, rf"Basis {alpha+1:02d}:  ${coefficient_label(alpha)}$",
           ("Physical decay region" if physical else "Full computed dispersion range")
           + "  |  All nine coupled SVFs; all other subtraction coefficients set to zero",
           basis.system.settings.epsilon, physical)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUTPUT_DIR/"kt_basis_dstar/stable_256/basis.npz")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR/"kt_basis_dstar/plots")
    parser.add_argument("--pdf", type=Path, default=OUTPUT_DIR/"pdf/kt_basis_dstar_solutions.pdf")
    parser.add_argument("--samples", type=int, default=360)
    parser.add_argument("--dpi", type=int, default=160)
    args = parser.parse_args(argv)
    if args.samples < 40:
        parser.error("Use at least 40 plotting samples.")
    args.output.mkdir(parents=True, exist_ok=True)
    args.pdf.parent.mkdir(parents=True, exist_ok=True)
    basis = BasisResult.load(args.input)
    setup_style()
    metadata = {"source_archive": str(args.input.resolve()),
                "source_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
                "epsilon_GeV2": basis.system.settings.epsilon,
                "parameter_order": PARAMETER_NAMES,
                "curves": "real and imaginary upper-rim SVFs; unit subtraction directions",
                "P_wave_axis": "symlog with linthresh=1 for nonzero Dpi threshold-pole SVFs",
                "pages": []}
    data = {}
    with PdfPages(args.pdf, metadata={"Title": "KT basis solutions: nine SVFs, twelve subtraction directions",
                                     "Author": "Dpipi numerical project",
                                     "Subject": "Finite-regulator benchmarks; not fit-ready physical amplitudes"}) as pdf:
        for physical in (True, False):
            label = "physical" if physical else "full_range"
            print(f"Evaluating {label} curves from the saved Cauchy representations...", flush=True)
            grids, values = evaluate_curves(basis, physical, args.samples)
            data[f"{label}_s"] = grids[0]
            data[f"{label}_D"] = grids[1]
            for wave, value in zip(WAVES, values):
                data[f"{label}_{wave}"] = value
            fig = overview(basis, grids, values, physical)
            pdf.savefig(fig)
            fig.savefig(args.output/f"overview_{label}.png", dpi=args.dpi)
            fig.savefig(args.output/f"overview_{label}.svg")
            metadata["pages"].append(f"Overview: {label}")
            plt.close(fig)
            for alpha, name in enumerate(PARAMETER_NAMES):
                fig = basis_page(basis, alpha, grids, values, physical)
                pdf.savefig(fig)
                fig.savefig(args.output/f"{alpha+1:02d}_{name}_{label}.png", dpi=args.dpi)
                metadata["pages"].append(f"{name}: {label}")
                plt.close(fig)
            print(f"Finished {label}: one overview and twelve coupled-basis pages.", flush=True)
    if basis.system.kernel is not None:
        raise RuntimeError("Plotting must not assemble or solve the KT operator.")
    np.savez_compressed(args.output/"plotted_values.npz", **data)
    metadata["pdf"] = str(args.pdf.resolve())
    (args.output/"plots.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(f"Saved {args.pdf.resolve()}", flush=True)


if __name__ == "__main__":
    main()

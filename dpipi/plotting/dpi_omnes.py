"""D-pi central Omnes functions and phases from the current KT inputs."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np

from dpipi import kinematics as kin
from dpipi.basis import Settings
from dpipi.paths import OUTPUT_DIR, PROJECT_ROOT
from dpipi.plotting.omnes import CHANNELS as ALL_CHANNELS, calculate as calculate_current
from dpipi.plotting.style import setup_style
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator, ScalarFormatter


DEFAULT_OUTPUT = OUTPUT_DIR / "dpi_omnes"
CHANNELS = tuple(channel for channel in ALL_CHANNELS if channel[0].startswith("dpi_"))
COLORS = ("#245b91", "#bf531e", "#197a68")
SOURCES = ("dpipi/dispersion.py", "dpipi/phases/omnes_inputs.py",
           "dpipi/phases/dpi.py", "dpipi/phases/dpi_pwave.py", "dpipi/kinematics.py",
           "dpipi/plotting/omnes.py", "dpipi/plotting/dpi_omnes.py")


def source_hashes():
    return {name: hashlib.sha256((PROJECT_ROOT / name).read_bytes()).hexdigest()
            for name in SOURCES}


def calculate(settings, samples=1200):
    """Use exactly the solver's phase factory, with a resolution comparison."""
    if samples < 100 or settings.phase_points < 64:
        raise ValueError("Use at least 100 plot samples and 64 phase points.")
    data, checks, provenance = calculate_current(settings, samples, channels=CHANNELS)
    for name, _, _, _ in CHANNELS:
        if checks[name]["grid_refinement_max_relative_change"] > 1.e-3:
            raise RuntimeError(f"Refine the phase grid: {name} changes by more than 0.1%.")
        if name == "dpi_P_threehalf":
            data[f"{name}_phase_x"] = np.array([
                kin.t_threshold, settings.dpi_match_energy**2, settings.dpi_tail_energy**2])
            data[f"{name}_phase_delta"] = np.zeros(3)
    return data, checks, provenance


def save_results(data, checks, provenance, settings, output, samples):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "omnes_functions.npz", **data)
    metadata = {
        "settings": asdict(settings), "samples": samples,
        "validation": checks, "provenance": provenance,
        "source_sha256": source_hashes(),
        "channel_order": [channel[0] for channel in CHANNELS],
        "normalization": "Omega(0)=1", "boundary": "upper rim t+i0",
        "units": {"t": "GeV^2", "energy": "GeV", "phase": "radians", "Omega": "dimensionless"},
        "statistical_error_bands": "Unavailable: the current Dpi inputs supply central parameters only.",
        "phase_refinement": [settings.phase_points // 2, settings.phase_points],
        "notes": [
            "Same Dpi input models and common masses as the current KT factory.",
            "P-wave I=3/2 is the assumed zero phase, so its Omnes function is exactly one.",
            "The S-wave phase is extracted from the elastic S-matrix element, not a production projection.",
            "Above dpi_match_energy the phases follow the continuation defined in the KT inputs.",
            "Constant asymptotic phases are integrated to infinity.",
            "Scalar Omnes functions; no coupled-channel Omnes matrix or KT solve is performed.",
            "Grid-refinement differences are numerical checks, not statistical error bands.",
        ],
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for name, _, _, _ in CHANNELS:
        value = data[f"{name}_omega"]
        table = np.column_stack((data[f"{name}_x"], data[f"{name}_energy"],
                                 value.real, value.imag, abs(value),
                                 np.rad2deg(data[f"{name}_arg"])))
        np.savetxt(output / f"{name}_omnes.csv", table, delimiter=",", comments="",
                   header="t_GeV2,sqrt_t_GeV,Re_Omega,Im_Omega,abs_Omega,phase_deg")
        x, delta = data[f"{name}_phase_x"], data[f"{name}_phase_delta"]
        np.savetxt(output / f"{name}_phase.csv", np.column_stack((x, np.sqrt(x), delta,
                       np.rad2deg(delta), (x > settings.dpi_match_energy**2).astype(int))),
                   delimiter=",", comments="",
                   header="t_GeV2,sqrt_t_GeV,phase_rad,phase_deg,is_continuation")
    (output / "README.txt").write_text(
        "D-pi central Omnes functions and phase inputs\n"
        "==========================================\n"
        "Reproduce: python -m dpipi plot-dpi-omnes\n"
        "Redraw cached arrays: python -m dpipi plot-dpi-omnes --replot\n"
        "Jupyter: notebooks/dpi_omnes.ipynb\n\n"
        "Four independent waves: S/P with I=1/2 and I=3/2.\n"
        "The I=3/2 P wave is a zero-phase input assumption.\n"
        "The current input provides central parameters only, with no uncertainty covariance.\n"
        "No statistical error bands are inferred from numerical convergence.\n"
        "The input model stops at 2.4 GeV by default. The shaded phase continuation\n"
        "to 3.5 GeV is the existing KT prescription, not an inelastic-channel prediction.\n"
        "Full Omnes plots cover the KT integration range; physical plots cover the decay range.\n"
        "D* overview panels use log/symlog scales; its separate close-up uses linear scales.\n"
        "All parameters, mass conventions, source hashes and checks are in metadata.json.\n")
    return metadata


def load_results(output, settings, samples):
    output = Path(output)
    metadata = json.loads((output / "metadata.json").read_text())
    if metadata["settings"] != asdict(settings) or metadata["samples"] != samples:
        raise ValueError("Cached settings differ. Use MODE='recompute' or matching settings.")
    if metadata["source_sha256"] != source_hashes():
        warnings.warn("Source files changed since this calculation; recompute to update the inputs.",
                      stacklevel=2)
    with np.load(output / "omnes_functions.npz", allow_pickle=False) as stored:
        data = {key: stored[key].copy() for key in stored.files}
    return data, metadata


def _title(name, quantity):
    isospin = "3/2" if name.endswith("threehalf") else "1/2"
    wave = "Swave" if "_S_" in name else "Pwave"
    return rf"$D\pi$ {quantity} $I={isospin}$ {wave}"


def _format_axis(ax):
    ax.grid(alpha=.22)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel(r"$t$ [GeV$^2$]")


def draw_omnes(data, settings, physical=False, wave=None):
    channels = CHANNELS if wave is None else tuple(c for c in CHANNELS if c[0] == wave)
    if not channels:
        raise ValueError(f"Unknown Dpi wave: {wave}")
    single = len(channels) == 1
    fig, axes = plt.subplots(len(channels), 3, squeeze=False,
                             figsize=(13.5, 3.8 if single else 11.6))
    fig.subplots_adjust(left=.08, right=.985, bottom=.18 if single else .065,
                        top=.88 if single else .965, hspace=.52, wspace=.34)
    end = kin.t_decay_max if physical else settings.dpi_cutoff
    for row, (name, index, _, _) in enumerate(channels):
        mask = data[f"{name}_x"] <= end + 1.e-12
        x, value = data[f"{name}_x"][mask], data[f"{name}_omega"][mask]
        for col, (values, ylabel) in enumerate(zip((value.real, value.imag, abs(value)),
                (r"$\mathrm{Re}\,\Omega$", r"$\mathrm{Im}\,\Omega$", r"$|\Omega|$"))):
            ax = axes[row, col]
            if index == 4:
                ax.set_yscale("log" if col == 2 else "symlog", **({} if col == 2 else {"linthresh": 1}))
            ax.plot(x, values, color=COLORS[col], lw=1.7)
            if col < 2:
                ax.axhline(0, color="#999999", lw=.6, zorder=0)
            ax.set_xlim(kin.t_threshold, end)
            if index != 4:
                ax.yaxis.set_major_locator(MaxNLocator(5))
            if index == 7:
                ax.set_ylim((-.05, .05) if col == 1 else (.9, 1.1))
            if not physical:
                ax.axvspan(kin.t_threshold, kin.t_decay_max, color="#d9e8ef", alpha=.3, zorder=0)
            ax.set_title(_title(name, "Omnès"), fontsize=11, loc="left", pad=9)
            ax.set_ylabel(ylabel)
            _format_axis(ax)
    return fig


def draw_phases(data, settings, provenance, continuation=False):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.0))
    fig.subplots_adjust(left=.08, right=.98, bottom=.10, top=.94, hspace=.35, wspace=.25)
    end = (settings.dpi_tail_energy + .1)**2 if continuation else settings.dpi_match_energy**2
    for ax, (name, index, _, _) in zip(axes.flat, CHANNELS):
        x = data[f"{name}_phase_x"]
        phase = data[f"{name}_phase_delta"]
        if continuation:
            x, phase = np.r_[x, end], np.r_[phase, phase[-1]]
        mask = x <= end
        ax.plot(x[mask], np.rad2deg(phase[mask]), color=COLORS[0], lw=1.8)
        ax.set(xlim=(kin.t_threshold, end), ylabel="Phase [degrees]", title=_title(name, "phase"))
        if continuation:
            ax.axvspan(settings.dpi_match_energy**2, end, color="#eeeeee", zorder=0)
            ax.text((settings.dpi_match_energy**2 + end)/2, .18, "Continuation",
                    transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=10, color="#666666")
        if index == 7:
            ax.set_ylim(-1, 1)
        _format_axis(ax)
    return fig


def draw_resonance(data, provenance):
    model = provenance["dpi_P_half_model"]
    center, width = model["phase_half_pi_t_GeV2"], model["denominator_half_width_t_GeV2"]
    t = data["dpi_P_half_x"]
    mask = abs(t-center) <= 15*width
    x = np.sqrt(t[mask])
    value = data["dpi_P_half_omega"][mask]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.0))
    fig.subplots_adjust(left=.09, right=.98, bottom=.12, top=.94, hspace=.36, wspace=.27)
    values = (value.real, value.imag, abs(value), np.rad2deg(data["dpi_P_half_arg"][mask]))
    labels = (r"$\mathrm{Re}\,\Omega$", r"$\mathrm{Im}\,\Omega$", r"$|\Omega|$", r"$\delta_1^{1/2}$ [degrees]")
    limits = np.sqrt(center+np.array([-15, 15])*width)
    for j, (ax, y, label) in enumerate(zip(axes.flat, values, labels)):
        ax.plot(x, y, color=COLORS[j % 3], lw=1.8)
        ax.set(xlim=limits, xlabel=r"$\sqrt{t}$ [GeV]",
               ylabel=label, title=_title("dpi_P_half", "phase" if j == 3 else "Omnès"))
        ax.grid(alpha=.22)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        if j == 3:
            ax.set_ylim(0, 180)
            ax.set_yticks([0, 45, 90, 135, 180])
        else:
            formatter = ScalarFormatter(useMathText=True)
            formatter.set_powerlimits((-3, 4))
            ax.yaxis.set_major_formatter(formatter)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-points", type=int, default=11200)
    parser.add_argument("--samples", type=int, default=1200)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--pdf", type=Path, default=OUTPUT_DIR / "pdf/dpi_omnes.pdf")
    parser.add_argument("--replot", action="store_true", help="Redraw the saved calculation.")
    args = parser.parse_args(argv)
    settings = Settings(phase_points=args.phase_points)
    if args.replot:
        data, metadata = load_results(args.output, settings, args.samples)
        checks, provenance = metadata["validation"], metadata["provenance"]
    else:
        data, checks, provenance = calculate(settings, args.samples)
        save_results(data, checks, provenance, settings, args.output, args.samples)
    setup_style()
    figures = [
        ("omnes_full_range", draw_omnes(data, settings)),
        ("omnes_physical_region", draw_omnes(data, settings, physical=True)),
        ("phase_inputs", draw_phases(data, settings, provenance)),
        ("phase_continuation", draw_phases(data, settings, provenance, continuation=True)),
        ("dstar_resonance", draw_resonance(data, provenance)),
    ]
    figures += [(name, draw_omnes(data, settings, wave=name)) for name, _, _, _ in CHANNELS]
    args.pdf.parent.mkdir(parents=True, exist_ok=True)
    # Complete the multipage PDF before switching to PNG/SVG renderers.
    with PdfPages(args.pdf, metadata={"Title": "D-pi Omnes functions and phase inputs"}) as pdf:
        for _, fig in figures:
            pdf.savefig(fig)
    for name, fig in figures:
        fig.savefig(args.output / f"{name}.png", dpi=180)
        fig.savefig(args.output / f"{name}.svg")
        plt.close(fig)
    print(json.dumps(checks, indent=2), flush=True)
    print(f"Saved figures in {args.output.resolve()} and {args.pdf.resolve()}", flush=True)


if __name__ == "__main__":
    main()

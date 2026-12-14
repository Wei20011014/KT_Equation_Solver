"""Global Fit I pi-pi Omnes functions with approximate parameter-error bands."""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/dpipi-plot-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from dpipi import kinematics as kin
from dpipi.basis import Settings
from dpipi.dispersion import AnalyticOmnes, cauchy_weights
from dpipi.paths import OUTPUT_DIR, PROJECT_ROOT
from dpipi.phases import pipi
from dpipi.phases.omnes_inputs import _phase_table
from dpipi.phases.pipi_parameters import ParameterizedPhase
from dpipi.phases.pipi_uncertainty import ERRORS, parameter_specification, sample_parameters
from dpipi.plotting.omnes import evaluate, independent_pv
from dpipi.plotting.style import setup_style


COLORS = ("#245b91", "#bf531e", "#197a68")
PROBABILITIES = (.16, .5, .84)


def phase_table(model, settings):
    # Square-root thresholds need more than a uniform energy grid. Include
    # the exact branch points and geometrically shrinking adjacent intervals.
    base, _ = _phase_table(kin.s_threshold, settings.pipi_match_energy,
                          settings.pipi_tail_energy, model, np.pi, settings.phase_points)
    count = max(64, settings.phase_points//20)
    offset = np.geomspace(1.e-8, .04, count)
    kk, pw = np.sqrt(pipi.S_KK), np.sqrt(pipi.S_PI_OMEGA)
    special = np.r_[2*kin.m_pi+offset, kk-offset, kk, kk+offset,
                    pw-offset, pw, pw+offset, pipi._E_MATCH]
    special = special[(special > 2*kin.m_pi) & (special < settings.pipi_match_energy)]
    knots = np.unique(np.r_[base, special**2])
    fitted = knots <= settings.pipi_match_energy**2
    phase = np.empty_like(knots)
    phase[fitted] = model(knots[fitted])
    phase[0] = 0.
    at_match = model(settings.pipi_match_energy**2)
    r = (np.sqrt(knots[~fitted])-settings.pipi_match_energy)/(
        settings.pipi_tail_energy-settings.pipi_match_energy)
    phase[~fitted] = at_match+r*r*(3-2*r)*(np.pi-at_match)
    return knots, phase


def log_modulus_weights(knots, s):
    """Linear map from phase nodes to Re log Omega, plus the exact pi tail.

    s/[y(y-s)] = 1/(y-s) - 1/y. Keeping the same parameter draw at all nodes
    preserves the induced phase correlations along the dispersion integral.
    """
    zero = cauchy_weights(knots, 0).real
    weights = np.concatenate([(cauchy_weights(knots, s[j:j+48]).real-zero)/np.pi
                              for j in range(0, len(s), 48)])
    tail = -np.log(np.abs(1-s/knots[-1]))
    return weights, tail


def quantiles(values):
    return np.quantile(values, PROBABILITIES, axis=0)


def calculate(settings, draws, seed, plot_points):
    energy = np.unique(np.r_[
        np.linspace(2*kin.m_pi+1.e-5, settings.pipi_match_energy, plot_points),
        np.linspace(2*kin.m_pi+1.e-5, kin.m_D1-kin.m_D, plot_points//2),
        np.linspace(.94, 1.04, 240), np.linspace(.73, .82, 100),
        np.sqrt(pipi.S_KK), np.sqrt(pipi.S_PI_OMEGA), kin.m_D1-kin.m_D])
    s = energy**2
    data = {"energy_GeV": energy, "s_GeV2": s,
            "probabilities": np.array(PROBABILITIES)}
    checks = {}
    for wave_index, wave in enumerate(("S0", "P")):
        print(f"{wave}: central input and dispersion weights", flush=True)
        central_parameters, specification = parameter_specification(wave)
        central_model = ParameterizedPhase(wave, central_parameters)
        knots, delta = phase_table(central_model, settings)
        omega = AnalyticOmnes(knots, delta, np.pi)
        central = evaluate(omega, s)
        weights, tail = log_modulus_weights(knots, s)
        fast = np.exp(weights@delta+tail+1j*omega.phase(s))
        matrix_error = float(np.max(np.abs(fast/central-1)))
        if matrix_error > 2.e-10:
            raise RuntimeError(f"Dispersion matrix disagreement: {matrix_error}")
        # Threshold and matching points of the exact existing solver factory.
        fitted = knots <= settings.pipi_match_energy**2
        r = (np.sqrt(knots[~fitted])-settings.pipi_match_energy)/(
            settings.pipi_tail_energy-settings.pipi_match_energy)
        blend = r*r*(3-2*r)
        real_samples = np.empty((draws, len(s)))
        imag_samples = np.empty_like(real_samples)
        modulus_samples = np.empty_like(real_samples)
        phase_samples = np.empty_like(real_samples)
        match_samples = np.empty(draws)
        draw_iterator = iter(sample_parameters(wave, draws, seed+wave_index))
        frozen_slope = central_model.matching_data[1] if wave == "S0" else None
        start = time.perf_counter()
        for first in range(0, draws, 64):
            last = min(first+64, draws)
            batch = np.empty((last-first, len(knots)))
            for j in range(last-first):
                # The inherited S0 error prescription holds the 1.4 GeV
                # high-side matching slope at its central value (2019 Eq.16).
                model = ParameterizedPhase(wave, next(draw_iterator), matching_slope=frozen_slope)
                batch[j, fitted] = model(knots[fitted])
                batch[j, 0] = 0.
                at_match = batch[j, np.flatnonzero(fitted)[-1]]
                batch[j, ~fitted] = at_match+blend*(np.pi-at_match)
                phase_samples[first+j] = np.interp(s, knots, batch[j])
                match_samples[first+j] = at_match
            modulus = np.exp(batch@weights.T+tail)
            phases = phase_samples[first:last]
            real_samples[first:last] = modulus*np.cos(phases)
            imag_samples[first:last] = modulus*np.sin(phases)
            modulus_samples[first:last] = modulus
            if last % 512 == 0 or last == draws:
                print(f"{wave}: {last}/{draws} draws ({time.perf_counter()-start:.1f} s)", flush=True)
        if not all(np.all(np.isfinite(v)) for v in
                   (real_samples, imag_samples, modulus_samples, phase_samples)):
            raise RuntimeError("Non-finite Monte Carlo draw; no samples were silently discarded.")
        data[f"{wave}_central"] = central
        data[f"{wave}_phase_central_rad"] = omega.phase(s)
        data[f"{wave}_phase_knots_GeV2"] = knots
        data[f"{wave}_phase_table_rad"] = delta
        for metric, samples in (("real", real_samples), ("imag", imag_samples),
                                ("modulus", modulus_samples), ("phase_rad", phase_samples)):
            data[f"{wave}_{metric}_quantiles"] = quantiles(samples)
        data[f"{wave}_match_phase_quantiles_rad"] = quantiles(match_samples)
        # Verify central numerical accuracy separately from input uncertainty.
        refined = Settings(**{**asdict(settings), "phase_points": 2*settings.phase_points})
        fine = AnalyticOmnes(*phase_table(central_model, refined), np.pi)
        refined_values = evaluate(fine, s)
        refinement = float(np.max(np.abs(central/refined_values-1)))
        probe_energy = np.unique(np.r_[.35, .553, .775, np.linspace(.975, 1.01, 100),
                                        1.1, 1.399, 1.4, 1.401, 1.5, 1.69])
        replica_refinement = 0.
        for parameters in sample_parameters(wave, 4, seed+wave_index):
            replica = ParameterizedPhase(wave, parameters, matching_slope=frozen_slope)
            coarse_replica = AnalyticOmnes(*phase_table(replica, settings), np.pi)
            fine_replica = AnalyticOmnes(*phase_table(replica, refined), np.pi)
            replica_refinement = max(replica_refinement, float(np.max(abs(
                evaluate(coarse_replica, probe_energy**2)/evaluate(fine_replica, probe_energy**2)-1))))
        pv_points = (.35, .553, .775, .98, .99115, 1.1, 1.5, 1.69)
        pv_error = max(abs(omega(e**2)/independent_pv(omega, e**2)-1) for e in pv_points)
        public = {"S0": pipi.delta_pipi_00, "P": pipi.delta_pipi_11}[wave]
        model_error = float(np.max(np.abs(central_model(s)-public(s, fit="I"))))
        phase_error = float(np.max(np.abs(central/abs(central)-np.exp(1j*omega.phase(s)))))
        half = quantiles(modulus_samples[:draws//2])
        full = data[f"{wave}_modulus_quantiles"]
        full_width = full[2]-full[0]
        mc_change = float(np.max(abs((half[2]-half[0])-full_width))/np.max(full_width))
        checks[wave] = {
            "central_matches_public_phase_max_error_rad": model_error,
            "dispersion_matrix_max_relative_error": matrix_error,
            "Omega0": [float(omega(0).real), float(omega(0).imag)],
            "upper_rim_phase_error": phase_error,
            "conjugate_rim_max_relative_error": float(np.max(abs(evaluate(omega, s, -1)/central.conjugate()-1))),
            "independent_PV_max_relative_error": float(pv_error),
            "phase_grid_doubling_max_relative_Omega_change": refinement,
            "first_four_replicas_grid_doubling_max_relative_Omega_change": replica_refinement,
            "phase_grid_doubling_physical_max_relative_Omega_change": float(
                np.max(abs(central[s <= kin.s_decay_max]/refined_values[s <= kin.s_decay_max]-1))),
            "half_vs_full_MC_modulus_band_width_max_change_over_peak_width": mc_change,
            "sample_count": draws, "discarded_samples": 0,
            "varied_parameter_count": len(specification),
        }
        if model_error > 1.e-10 or phase_error > 2.e-10 or pv_error > 2.e-8 or max(refinement, replica_refinement) > .0002:
            raise RuntimeError(f"Numerical validation failed for {wave}: {checks[wave]}")
    return data, checks


def draw_omnes(data, physical):
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
    fig.subplots_adjust(left=.075, right=.985, bottom=.09, top=.83, hspace=.42, wspace=.28)
    fig.suptitle(r"$\pi\pi$ Omnès functions | Global Fit I", fontsize=21, x=.075, ha="left", y=.97)
    subtitle = "Physical decay region" if physical else "From threshold to 1.70 GeV"
    fig.text(.075, .905, subtitle+r"  ·  Upper rim $s+i0$  ·  $\Omega(0)=1$", fontsize=12, color="#444444")
    s = data["s_GeV2"]
    selected = s <= kin.s_decay_max if physical else np.ones(s.shape, bool)
    x = s[selected]
    for row, wave in enumerate(("S0", "P")):
        central = data[f"{wave}_central"][selected]
        label = r"S wave, $I=0$" if wave == "S0" else r"P wave, $I=1$"
        for col, (metric, title, values) in enumerate(zip(
                ("real", "imag", "modulus"), (r"$\mathrm{Re}\,\Omega$", r"$\mathrm{Im}\,\Omega$", r"$|\Omega|$"),
                (central.real, central.imag, abs(central)))):
            ax = axes[row, col]
            low, _, high = data[f"{wave}_{metric}_quantiles"][:, selected]
            ax.fill_between(x, low, high, color=COLORS[col], alpha=.22, linewidth=0)
            ax.plot(x, values, color=COLORS[col], lw=1.7)
            ax.axhline(0, color="#999999", lw=.6, zorder=0)
            ax.set_title(label+"  |  "+title, fontsize=12, loc="left", pad=9)
            ax.set_xlabel(r"$s$ [GeV$^2$]")
            ax.set_xlim(x[0], x[-1])
            ax.grid(alpha=.22)
            if not physical:
                ax.axvspan(x[0], kin.s_decay_max, color="#d9e8ef", alpha=.35, zorder=0)
                ax.text((x[0]+kin.s_decay_max)/2, .5, "Decay region", rotation=90,
                        transform=ax.get_xaxis_transform(), ha="center", va="center",
                        fontsize=7.5, color="#8196a1", zorder=1)
    return fig


def draw_phases(data, settings):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    fig.subplots_adjust(left=.07, right=.98, bottom=.14, top=.82, wspace=.22)
    fig.suptitle(r"$\pi\pi$ phase inputs | Global Fit I", x=.07, ha="left", y=.96, fontsize=20)
    extra = np.linspace(settings.pipi_match_energy, 2.2, 220)
    r = np.clip((extra-settings.pipi_match_energy)/(settings.pipi_tail_energy-settings.pipi_match_energy), 0, 1)
    blend = r*r*(3-2*r)
    for ax, wave, title in zip(axes, ("S0", "P"), (r"S wave, $I=0$: $\delta_0^0$", r"P wave, $I=1$: $\delta_1^1$")):
        qs = data[f"{wave}_phase_rad_quantiles"]
        central = data[f"{wave}_phase_central_rad"]
        match = data[f"{wave}_match_phase_quantiles_rad"]
        ext = match[:, None]+blend*(np.pi-match[:, None])
        center_ext = central[-1]+blend*(np.pi-central[-1])
        x = np.r_[data["s_GeV2"], extra[1:]**2]
        y = np.rad2deg(np.r_[central, center_ext[1:]])
        q = np.rad2deg(np.c_[qs, ext[:, 1:]])
        ax.fill_between(x, q[0], q[2], color=COLORS[0], alpha=.23)
        ax.plot(x, y, color=COLORS[0], lw=1.8)
        ax.axvspan(settings.pipi_match_energy**2, settings.pipi_tail_energy**2, color="#eeeeee", zorder=0)
        ax.axvline(settings.pipi_match_energy**2, color="#888888", ls="--", lw=.8)
        ax.axvline(settings.pipi_tail_energy**2, color="#888888", ls=":", lw=.8)
        ax.set(title=title, xlabel=r"$s$ [GeV$^2$]", ylabel="Phase [degrees]", xlim=(x[0], x[-1]))
        for position, label in (
                (settings.pipi_match_energy**2,
                 "Continuation\n" + rf"$\sqrt{{s}}={settings.pipi_match_energy:.2f}$ GeV"),
                (settings.pipi_tail_energy**2,
                 r"$\delta=\pi$" + "\n" + rf"$\sqrt{{s}}={settings.pipi_tail_energy:.2f}$ GeV")):
            ax.annotate(label, xy=(position, .22), xycoords=ax.get_xaxis_transform(),
                        xytext=(5, 0), textcoords="offset points", ha="left", va="top",
                        fontsize=8.5, color="#555555", linespacing=1.5,
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": .8, "pad": 1.5})
        ax.grid(alpha=.22)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--phase-points", type=int, default=5600)
    parser.add_argument("--plot-points", type=int, default=650)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR/"pipi_omnes_global_fit_I")
    parser.add_argument("--pdf", type=Path, default=OUTPUT_DIR/"pdf/pipi_omnes_global_fit_I.pdf")
    parser.add_argument("--replot", action="store_true", help="Use saved numerical arrays without resampling.")
    args = parser.parse_args(argv)
    if args.draws < 128 or args.phase_points < 500 or args.plot_points < 100:
        parser.error("Require at least 128 draws, 500 phase nodes, 100 plot points.")
    settings = Settings(phase_points=args.phase_points, pipi_fit="I")
    args.output.mkdir(parents=True, exist_ok=True)
    args.pdf.parent.mkdir(parents=True, exist_ok=True)
    archive = args.output/"omnes_with_bands.npz"
    if args.replot:
        with np.load(archive, allow_pickle=False) as stored:
            data = dict(stored)
        settings = Settings(**json.loads((args.output/"metadata.json").read_text())["settings"])
    else:
        data, checks = calculate(settings, args.draws, args.seed, args.plot_points)
        np.savez_compressed(archive, **data)
        metadata = {"settings": asdict(settings), "draws": args.draws, "seed": args.seed,
                    "formula": "Omega(s)=exp[s/pi integral delta(x)/(x*(x-s-i0)) dx], Omega(0)=1",
                    "band": "pointwise 16th-84th percentiles; independent Gaussian parameter draws",
                    "covariance": "diagonal approximation; published full covariance unavailable",
                    "sources": {"P": "https://arxiv.org/html/2412.15327v2#S3.T1",
                                "S0": "https://arxiv.org/html/2412.15327v2#A2.T11"},
                    "parameter_errors": ERRORS, "validation": checks,
                    "quadrature_grid": "Uniform energy nodes augmented geometrically at pi-pi, KK, pi-omega thresholds, and exact 1.4 GeV matching point",
                    "matching_uncertainty_convention": {
                        "S0": "High-side matching slope at 1.4 GeV fixed to central value, following 2019 Eq.(16); matching value varies. Individual draws need not be C1 at this point.",
                        "P": "Matching value and slope recomputed for each draw, using 2025 Eqs.(16-17)."},
                    "varied_parameters": {wave: [dict(field=field, index=index, central=mean, sigma=sigma)
                        for field, index, mean, sigma in parameter_specification(wave)[1]] for wave in ("S0", "P")},
                    "fixed_inputs": {"m_pi_GeV": pipi.M_PI, "m_K_GeV": pipi.M_K,
                        "m_omega_GeV": pipi.M_OMEGA, "KT_pion_mass_GeV": kin.m_pi,
                        "S0_sqrt_sp_GeV": [pipi._S0_FITS["I"].sqrt_sp.real, pipi._S0_FITS["I"].sqrt_sp.imag]},
                    "excluded_uncertainties": ["parameter correlations", "high-energy continuation model",
                                               "fixed masses and pole", "coupled-channel Omnes model"],
                    "source_sha256": {name: hashlib.sha256((PROJECT_ROOT/name).read_bytes()).hexdigest()
                        for name in ("dpipi/phases/pipi.py", "dpipi/phases/pipi_parameters.py",
                                     "dpipi/phases/pipi_uncertainty.py", "dpipi/dispersion.py",
                                     "dpipi/plotting/pipi_omnes.py")}}
        (args.output/"metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
        (args.output/"README.txt").write_text(
            "PI-PI OMNES FUNCTIONS: GLOBAL FIT I\n\n"
            "S0: angular momentum 0, isospin 0. P: angular momentum 1, isospin 1.\n"
            "Omega(s) = exp[(s/pi) integral_{4 mpi^2}^infinity delta(x)/(x*(x-s-i0)) dx].\n"
            "Upper rim; one subtraction in log Omega; Omega(0)=1. s is in GeV^2.\n"
            "The central phase functions and high-energy prescription agree with the active KT factory.\n"
            "The fitted phase is used through sqrt(s)=1.70 GeV; smoothstep in energy to pi at\n"
            "2.00 GeV; a constant pi tail is integrated analytically to infinity.\n"
            "Above inelastic thresholds this remains a scalar phase-input model.\n\n"
            "UNCERTAINTY INTERPRETATION\n"
            f"{args.draws} independent Gaussian parameter draws per wave; seeds {args.seed} and {args.seed+1}.\n"
            "Shading is the pointwise 16th-84th percentile interval, not a simultaneous confidence band.\n"
            "Solid lines use the published central parameters, not the sample median.\n"
            "Errors: arXiv:2412.15327v2 Tables 1 (P) and 11 (S0), in metadata.json.\n"
            "No full parameter covariance was found in the paper or linked materials.\n"
            "A diagonal covariance is ASSUMED; these are approximate propagated parameter-error bands,\n"
            "not a reconstruction of the authors' correlated bands or a full model uncertainty.\n"
            "Each draw is used across the whole phase curve and dispersion integral, preserving\n"
            "the correlations between energy points induced by the parameterization.\n"
            "S0 matching slope at 1.4 GeV is fixed in the high-energy error calculation as specified\n"
            "after Eq.(16) of the 2019 paper. Its matching value varies; this error prescription\n"
            "can produce a derivative discontinuity in individual draws at that matching point.\n"
            "P matching value and slope are both recomputed for each draw.\n"
            "High-energy elasticity parameters do not enter the phase-only Omnes integral.\n"
            "Fixed masses, the S0 pole, and the prescribed high-energy continuation are not varied.\n"
            "Grid-refinement and independent principal-value checks are recorded separately.\n\n"
            "FILES\n"
            "omnes_full_range.png/svg: Re, Im and modulus for both waves through sqrt(s)=1.7 GeV.\n"
            "omnes_physical_region.png/svg: zoom to the physical D1 -> D pi pi region.\n"
            "phase_inputs.png/svg: phases, bands and prescribed tail.\n"
            "S0_omnes.csv, P_omnes.csv: central values and pointwise quantiles.\n"
            "omnes_with_bands.npz: numerical curves and phase tables (no pickled objects).\n"
            "metadata.json: inputs, assumptions, validation and source hashes.\n\n"
            "REPRODUCE\n"
            f"python -m dpipi plot-pipi-omnes --draws {args.draws} --seed {args.seed} "
            f"--phase-points {args.phase_points} --plot-points {args.plot_points}\n\n"
            "SOURCES\nhttps://arxiv.org/abs/2412.15327v2\n"
            "https://arxiv.org/abs/1907.13162v2\n"
            "https://doi.org/10.1140/epjc/s10052-024-13589-6\n")
        for wave in ("S0", "P"):
            central = data[f"{wave}_central"]
            columns = [data["s_GeV2"], data["energy_GeV"], central.real, central.imag, abs(central)]
            names = ["s_GeV2", "sqrt_s_GeV", "Re_central", "Im_central", "abs_central"]
            for metric in ("real", "imag", "modulus", "phase_rad"):
                columns.extend(data[f"{wave}_{metric}_quantiles"])
                names.extend(f"{metric}_q{q}" for q in (16, 50, 84))
            np.savetxt(args.output/f"{wave}_omnes.csv", np.array(columns).T,
                       delimiter=",", header=",".join(names), comments="")
        print(json.dumps(checks, indent=2), flush=True)
    setup_style()
    figures = (("omnes_full_range", draw_omnes(data, False)),
               ("omnes_physical_region", draw_omnes(data, True)),
               ("phase_inputs", draw_phases(data, settings)))
    # Finish the PDF before switching renderers: interleaved SVG export can
    # disturb font rendering on subsequent pages of a multi-page PDF.
    with PdfPages(args.pdf, metadata={"Title": "Pi-pi Omnes functions, Global Fit I",
                                     "Subject": "S0 and P-wave phases and Omnes functions"}) as pdf:
        for _, figure in figures:
            pdf.savefig(figure)
    for name, figure in figures:
        figure.savefig(args.output/f"{name}.png", dpi=200)
        figure.savefig(args.output/f"{name}.svg")
        plt.close(figure)
    print(f"Saved figures in {args.output.resolve()} and {args.pdf.resolve()}", flush=True)


if __name__ == "__main__":
    main()

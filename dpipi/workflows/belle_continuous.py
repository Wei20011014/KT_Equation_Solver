"""Evaluate continuous dipion spectra at fixed fitted KT coefficients.

No refitting or smoothing of histogram heights is performed. Analytic SVFs
are evaluated at each requested mass and integrated over the accepted t
intervals. Both panels use the same observed counts and fixed background.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import simpson
from scipy.stats import chi2

from dpipi import amplitude, crossing, kinematics as kin
from dpipi.basis import BasisResult
from dpipi.channels import PARAMETER_NAMES
from dpipi.paths import OUTPUT_DIR
from dpipi.workflows.belle_fit import PROCESS
from dpipi.workflows.belle_fit_analysis import write_json


class FixedCoefficientEvaluator:
    """Project linear SVF columns once, then evaluate their analytic formula.

    This avoids evaluating twelve unused columns at each quadrature point.
    It is algebraically the same as physical_form_factor_basis @ coefficients;
    each Cauchy integral and each Omnes function is still directly evaluated.
    """

    def __init__(self, basis, coefficients):
        self.basis = basis
        self.coefficients = np.asarray(coefficients, complex)
        if self.coefficients.ndim != 2 or self.coefficients.shape[0] != len(PARAMETER_NAMES):
            raise ValueError("Expected coefficient columns of shape (12, nmodels).")
        self.projected_hats = basis.hats@self.coefficients
        w = amplitude.PHYSICAL_S_MATRIX[amplitude.PROCESS_ORDER.index(PROCESS)]
        self.source_weights = (w, w@crossing.C_S_FROM_T, w@crossing.C_S_FROM_U)

    def form_factors(self, s, t):
        s, t = np.broadcast_arrays(np.asarray(s, float), np.asarray(t, float))
        if s.ndim != 1:
            raise ValueError("Expected one-dimensional arrays of quadrature points.")
        u = kin.Sigma-s-t
        fa = np.zeros((len(s), self.coefficients.shape[1]), complex)
        fb = np.zeros_like(fa)
        system = self.basis.system
        for source, x, iso_weights in zip(("s", "t", "u"), (s, t, u), self.source_weights):
            values, inverse = np.unique(x, return_inverse=True)
            cache = {}
            for iso, weight in enumerate(iso_weights):
                if weight == 0:
                    continue
                for wave, af, bf in system._source_factors(source, s, t, u, iso, mass2=kin.m_D1**2):
                    block, polynomials = system._evaluation_blocks(wave, values, side=1, cache=cache)
                    svf = np.zeros((len(values), self.coefficients.shape[1]), complex)
                    if block is not None:
                        lo, hi = system.offsets[wave:wave+2]
                        svf += block@self.projected_hats[lo:hi]
                    for column, polynomial in polynomials.items():
                        svf += polynomial[:, None]*self.coefficients[column]
                    fa += weight*af[:, None]*svf[inverse]
                    fb += weight*bf[:, None]*svf[inverse]
        return fa, fb


def spectrum_quadrature(masses, t_order, delta_dstar, veto_half_width):
    """Return s,t,weights,point_index for G(m)=2m integral |H|^2/3 dt."""
    masses = np.asarray(masses, float)
    if masses.ndim != 1 or np.any(~np.isfinite(masses)) or t_order < 2:
        raise ValueError("Expected finite mass points and t_order >= 2.")
    nodes, weights = leggauss(t_order)
    veto = (kin.m_D+delta_dstar+np.array([-1., 1.])*veto_half_width)**2
    sp, tp, wp, ip = [], [], [], []
    for i, mass in enumerate(masses):
        if not 2*kin.m_pi < mass < kin.m_D1-kin.m_D:
            continue
        s = mass*mass
        tlo, thi = kin.t_of_s_z(s, 1.), kin.t_of_s_z(s, -1.)
        for lower, upper in ((tlo, min(thi, veto[0])), (max(tlo, veto[1]), thi)):
            if upper <= lower:
                continue
            features = veto[1]+np.array([.015, .05, .15, .4])
            breaks = np.unique(np.r_[lower, features[(features > lower) & (features < upper)], upper])
            for a, b in zip(breaks[:-1], breaks[1:]):
                sp.extend(np.full(t_order, s))
                tp.extend((a+b)/2+(b-a)/2*nodes)
                wp.extend(2*mass*(b-a)/2*weights)
                ip.extend(np.full(t_order, i, int))
    return tuple(np.asarray(x) for x in (sp, tp, wp, ip))


def evaluate_spectrum(evaluator, masses, t_order, metadata, progress=print):
    s, t, weights, index = spectrum_quadrature(
        masses, t_order, metadata["delta_Dstar_D0_GeV"], metadata["veto_half_width_GeV"])
    result = np.zeros((len(masses), evaluator.coefficients.shape[1]))
    for start in range(0, len(s), 512):
        sl = slice(start, start+512)
        fa, fb = evaluator.form_factors(s[sl], t[sl])
        ss = np.broadcast_to(s[sl, None], fa.shape)
        tt = np.broadcast_to(t[sl, None], fa.shape)
        h = amplitude.helicity_amplitudes_s(ss, tt, kin.Sigma-ss-tt, fa, fb)
        intensity = (abs(h["H0"])**2+abs(h["Hperp"])**2)/3
        for j in range(result.shape[1]):
            result[:, j] += np.bincount(index[sl], weights=weights[sl]*intensity[:, j], minlength=len(masses))
        if progress and start % 16384 == 0:
            progress(f"Continuous spectrum: {start}/{len(s)} quadrature points", flush=True)
    return result


def plot_comparison(folder, masses, signal_per_bin, fits, edges, counts, background, pdf_path=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 200, "svg.fonttype": "path", "pdf.fonttype": 42,
                         "pdf.use14corefonts": False})
    names = ["full"]
    signal_per_bin = signal_per_bin[:, [list(fits).index(name) for name in names]]
    colors = {"full": "#b54734"}
    labels = {"full": "KT fit"}
    centers = (edges[:-1]+edges[1:])/2
    lower = np.where(counts > 0, .5*chi2.ppf(.158655254, 2*np.maximum(counts, 1)), 0)
    upper = .5*chi2.ppf(.841344746, 2*(counts+1))
    errors = [counts-lower, upper-counts]
    fig, axes = plt.subplots(2, 1, figsize=(10, 9.5), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.25], "hspace": .23})
    top, bottom = axes
    top.stairs(background, edges, fill=True, color="#c5d6e7", label="Background", zorder=1)
    for name in names:
        top.stairs(fits[name]["mu"], edges, color=colors[name], linewidth=1.8,
                   linestyle="-" if name == "full" else "--", label=labels[name]+" + background", zorder=3)
    top.errorbar(centers, counts, xerr=np.diff(edges)/2, yerr=errors, fmt="o", color="#20262c",
                 markersize=4, capsize=2, elinewidth=.9, label="Original counts used in the fit", zorder=5)
    top.set_title("(a) Actual fit: observed counts and bin-integrated predictions", loc="left", fontsize=12, weight="bold")
    top.set_ylabel("Events / 20 MeV")
    top.set_ylim(0, max(upper)*1.24)
    top.legend(frameon=False, loc="upper left", fontsize=9, ncol=2)

    bottom.axhline(0, color="#85909b", linewidth=.8)
    bottom.errorbar(centers, counts-background, xerr=np.diff(edges)/2, yerr=errors, fmt="o",
                    color="#20262c", markersize=4.5, capsize=2, elinewidth=.9,
                    label="Same data, background subtracted", zorder=5)
    for j, name in enumerate(names):
        bottom.plot(masses, signal_per_bin[:, j], color=colors[name], linewidth=2.2,
                    linestyle="-" if name == "full" else "--", label=labels[name], zorder=4)
    bottom.set_title("(b) Continuous theoretical signal at the fitted parameters", loc="left", fontsize=12, weight="bold")
    bottom.set_ylabel("Signal events / 20 MeV")
    bottom.set_xlabel(r"$m(\pi^+\pi^-)$ [GeV]", fontsize=13)
    bottom.set_ylim(min(-3.2, float(np.min(lower-background))-.8),
                    max(float(np.max(upper-background)), float(np.max(signal_per_bin)))*1.22)
    bottom.legend(frameon=False, loc="upper left", fontsize=9)
    for ax in axes:
        ax.set_xlim(edges[0], edges[-1]); ax.grid(axis="y", alpha=.15)
    fig.suptitle("KT fit (12 parameters)", fontsize=16, weight="bold", x=.105, ha="left", y=.985)
    fig.subplots_adjust(left=.105, right=.97, top=.91, bottom=.085)
    fig.savefig(folder/"continuous_theory_vs_data.png")
    fig.savefig(folder/"continuous_theory_vs_data.svg")
    plt.close(fig)

    # A standalone view puts the requested continuous curve and the same
    # data (background shifted only for display) in one large plotting area.
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.axhline(0, color="#85909b", linewidth=.8)
    ax.errorbar(centers, counts-background, xerr=np.diff(edges)/2, yerr=errors,
                fmt="o", color="#20262c", markersize=4.5, capsize=2, elinewidth=.9,
                label="Fitted data, background subtracted", zorder=5)
    for j, name in enumerate(names):
        ax.plot(masses, signal_per_bin[:, j], color=colors[name], linewidth=2.2,
                linestyle="-" if name == "full" else "--", label=labels[name], zorder=4)
    ax.set(xlim=(edges[0], edges[-1]), xlabel=r"$m(\pi^+\pi^-)$ [GeV]",
           ylabel="Signal events / 20 MeV")
    ax.set_ylim(min(-3.2, float(np.min(lower-background))-.8),
                max(float(np.max(upper-background)), float(np.max(signal_per_bin)))*1.12)
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    ax.grid(axis="y", alpha=.15)
    ax.set_title("KT fit (12 parameters)", loc="left", fontsize=15, weight="bold", pad=15)
    fig.subplots_adjust(left=.105, right=.97, top=.88, bottom=.12)
    fig.savefig(folder/"continuous_signal_vs_data.png")
    fig.savefig(folder/"continuous_signal_vs_data.svg")
    if pdf_path is not None:
        pdf_path = Path(pdf_path)
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(pdf_path)
    plt.close(fig)


def load_fitted_basis(metadata, basis_path=None):
    """Load the fitted basis, allowing its location to change but not its data."""
    path = Path(basis_path) if basis_path is not None else Path(metadata["basis"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["basis_sha256"]:
        raise ValueError("The KT basis differs from the fitted basis.")
    return BasisResult.load(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-folder", type=Path, default=OUTPUT_DIR / "belle_2005_fit/preliminary")
    parser.add_argument("--basis", type=Path,
                        help="Relocated fitted basis; must match the SHA-256 stored in the mass cache.")
    parser.add_argument("--mass-step-mev", type=float, default=.2)
    parser.add_argument("--t-order", type=int, default=24)
    parser.add_argument("--pdf-output", type=Path, default=OUTPUT_DIR / "pdf/kt_fit_12_parameters.pdf")
    parser.add_argument("--replot", action="store_true")
    args = parser.parse_args(argv)
    folder = args.fit_folder
    report_path = folder/"fit_results.json"
    report = json.loads(report_path.read_text())
    with np.load(folder/"mass_cache.npz", allow_pickle=False) as archive:
        edges, counts, background = (archive[k].copy() for k in ("edges", "counts", "background"))
        matrices = archive["matrices"].copy()
        metadata = json.loads(str(archive["metadata"]))
    fits = report["fits"]
    coefficients = np.zeros((len(PARAMETER_NAMES), len(fits)))
    for j, fit in enumerate(fits.values()):
        coefficients[fit["columns"], j] = fit["coefficients"]
    normalization = np.einsum("ik,ij,jk->k", coefficients, matrices.sum(axis=0).real, coefficients)
    yields = np.array([fit["signal_yield"] for fit in fits.values()])
    continuous_path = folder/"continuous_spectrum.npz"
    if args.replot:
        with np.load(continuous_path, allow_pickle=False) as saved:
            masses, spectrum = saved["masses_GeV"].copy(), saved["raw_spectrum"].copy()
            saved_coefficients, saved_yields = saved["coefficients"].copy(), saved["signal_yields"].copy()
            saved_normalization = saved["normalization"].copy()
            saved_metadata = json.loads(str(saved["metadata"]))
        if not np.array_equal(coefficients, saved_coefficients) or not np.array_equal(yields, saved_yields):
            raise ValueError("Saved spectrum uses different fitted parameters; evaluate it again.")
        if not np.array_equal(normalization, saved_normalization) or saved_metadata != metadata:
            raise ValueError("Saved spectrum uses different normalization or physics inputs; evaluate it again.")
    else:
        if args.mass_step_mev <= 0 or args.t_order < 2:
            parser.error("Require a positive mass spacing and t_order >= 2.")
        count = int(np.ceil((edges[-1]-edges[0])/(args.mass_step_mev*.001)))
        veto = (kin.m_D+metadata["delta_Dstar_D0_GeV"]+np.array([-1., 1.])*metadata["veto_half_width_GeV"])**2
        landmarks = [2*kin.m_pi]
        for cut in veto:
            if kin.t_threshold < cut < kin.t_decay_max:
                landmarks.extend(np.sqrt(kin.s_limits_at_t(cut)))
        # Decimal mass-bin edges and linspace can differ by one ulp. Merge
        # them before using nonuniform Simpson integration for validation.
        masses = np.unique(np.round(np.r_[np.linspace(edges[0], edges[-1], count+1), edges,
                                          [x for x in landmarks if edges[0] < x < edges[-1]]], 12))
        basis = load_fitted_basis(metadata, args.basis)
        evaluator = FixedCoefficientEvaluator(basis, coefficients)
        # Compare the optimized linear projection against the public full-basis API.
        probe_m = np.linspace(.285, .548, 17)
        probe_s = probe_m**2
        probe_t = kin.t_of_s_z(probe_s, np.linspace(-.9, .9, len(probe_s)))
        public = basis.physical_form_factor_basis(probe_s, probe_t, process=PROCESS, real_mass=True)
        direct = evaluator.form_factors(probe_s, probe_t)
        projection_error = max(float(np.max(abs(a-b@coefficients))/max(1., np.max(abs(b@coefficients))))
                               for a, b in zip(direct, public))
        if projection_error > 2.e-10:
            raise RuntimeError(f"Coefficient projection disagrees with public API: {projection_error}.")
        spectrum = evaluate_spectrum(evaluator, masses, args.t_order, metadata)
        check_m = np.unique(np.r_[np.linspace(.28, .549, 35), landmarks])
        check_m = check_m[(check_m >= edges[0]) & (check_m <= edges[-1])]
        low_order = evaluate_spectrum(evaluator, check_m, args.t_order, metadata, progress=None)
        high_order = evaluate_spectrum(evaluator, check_m, 2*args.t_order, metadata, progress=None)
        scaling = .02*yields/normalization
        bin_integrals = np.array([simpson(spectrum[(masses >= a) & (masses <= b)],
                                               x=masses[(masses >= a) & (masses <= b)], axis=0)
                                  for a, b in zip(np.round(edges[:-1], 12), np.round(edges[1:], 12))])
        cached_signal = np.column_stack([fit["signal"] for fit in fits.values()])
        checks = {
            "fit_results_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
            "basis_sha256": metadata["basis_sha256"], "models": list(fits),
            "mass_grid_points": len(masses), "max_mass_spacing_MeV": float(np.max(np.diff(masses))*1000),
            "t_quadrature_order": args.t_order,
            "public_basis_projection_relative_error": projection_error,
            "max_pointwise_order_doubling_difference_events_per_20MeV": np.max(abs(high_order-low_order)*scaling, axis=0),
            "max_reintegrated_bin_difference_events": np.max(abs(bin_integrals*yields/normalization-cached_signal), axis=0),
            "reintegrated_signal_yields": bin_integrals.sum(axis=0)*yields/normalization,
            "fitted_signal_yields": yields,
            "normalization": "Same fit-window integral as the original fit cache, not renormalized to the displayed points.",
            "method": "Direct analytic finite-epsilon SVFs at fixed m, accepted t integration with the original D* veto; no smoothing or interpolation of bin heights.",
            "data_display": "Top panel: original counts and bin-integrated total predictions. Bottom: identical counts minus fixed background. Both use newly computed 68.27% Poisson intervals from the original counts, shifted unchanged below; display only, not the paper's error bars.",
        }
        write_json(folder/"continuous_validation.json", checks)
        np.savez_compressed(continuous_path, masses_GeV=masses, raw_spectrum=spectrum,
                            coefficients=coefficients, signal_yields=yields, normalization=normalization,
                            metadata=np.array(json.dumps(metadata)))
        print(json.dumps({key: value for key, value in checks.items() if isinstance(value, (int, float, str))}, indent=2), flush=True)
    signal_per_bin = .02*spectrum*yields/normalization
    with (folder/"continuous_theory.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mass_GeV"]+[name+"_signal_events_per_20MeV" for name in fits])
        writer.writerows(np.column_stack((masses, signal_per_bin)))
    plot_comparison(folder, masses, signal_per_bin, fits, edges, counts, background, args.pdf_output)
    print((folder/"continuous_theory_vs_data.png").resolve(), flush=True)


if __name__ == "__main__":
    main()

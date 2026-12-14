"""Fit and bootstrap the saved, veto-aware Belle mass interference matrices."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import xlogy
from scipy.stats import chi2

from dpipi.channels import PARAMETER_NAMES
from dpipi.experimental_fitting import PoissonBasis, fit_poisson_basis


MODELS = {"full": list(range(12)), "reduced": [0, 1, 8]}


def json_ready(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (int, np.integer)):
        return int(value)
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(json_ready(value), indent=2, allow_nan=False)+"\n")


def predict_fine(fine, model, white):
    columns = model.columns
    raw = model.transform@white
    return np.einsum("i,bij,j->b", raw, fine[:, columns][:, :, columns].real, raw)


def bootstrap(model, fit, counts, background, fine, size, starts, seed, output):
    rng = np.random.default_rng(seed)
    sampled_n, vectors, coefficients, means, fine_signals, yields, deviances, success, gradients = [], [], [], [], [], [], [], [], []
    for i in range(size):
        n = rng.poisson(fit["mu"])
        result = fit_poisson_basis(model, n, background, starts=starts,
                                   seed=seed+7919*(i+1), initial=fit)
        if not result["success"]:
            retry = fit_poisson_basis(model, n, background, starts=max(32, 2*starts),
                                      seed=seed+99991+i, initial=result)
            if retry["deviance"] <= result["deviance"]:
                result = retry
        sampled_n.append(n)
        vectors.append(result["white_amplitude"])
        c = result["coefficients"]
        coefficients.append(c if c is not None else np.full(model.ncoeff, np.nan))
        means.append(result["mu"])
        fine_signals.append(predict_fine(fine, model, result["white_amplitude"]))
        yields.append(result["signal_yield"])
        deviances.append(result["deviance"])
        success.append(result["success"])
        gradients.append(result["gradient_norm"])
        if i % 25 == 0:
            print(f"Bootstrap {output.stem}: {i}/{size}", flush=True)
    arrays = dict(sampled_counts=np.array(sampled_n), white_amplitudes=np.array(vectors),
                  coefficients=np.array(coefficients), means=np.array(means),
                  fine_signals=np.array(fine_signals), signal_yields=np.array(yields),
                  deviances=np.array(deviances), success=np.array(success), gradients=np.array(gradients))
    np.savez_compressed(output, **arrays)
    return arrays


def summarize_bootstrap(arrays, fit):
    size = len(arrays["deviances"])
    if not np.all(arrays["success"]):
        raise RuntimeError("Resolve failed bootstrap fits before reporting uncertainties or goodness of fit.")
    passed = int(np.count_nonzero(arrays["deviances"] >= fit["deviance"]))
    p = (passed+1)/(size+1)
    return {
        "replicates": size, "converged": int(np.count_nonzero(arrays["success"])),
        "deviance_tail_count": passed, "gof_p_value": p,
        "gof_mc_standard_error": np.sqrt(p*(1-p)/(size+1)),
        "percentile_levels": [16, 50, 84],
        "signal_yield_percentiles": np.percentile(arrays["signal_yields"], [16, 50, 84], axis=0),
        "coefficient_percentiles": np.nanpercentile(arrays["coefficients"], [16, 50, 84], axis=0),
        "mean_percentiles": np.percentile(arrays["means"], [16, 50, 84], axis=0),
        "fine_signal_percentiles": np.percentile(arrays["fine_signals"], [16, 50, 84], axis=0),
        "coefficient_covariance_empirical": np.cov(arrays["coefficients"].T),
        "note": "Parametric Poisson bootstrap with re-fitting and fixed backgrounds. Percentile ranges describe the fitted estimator distribution; they are not coverage-calibrated confidence intervals. Coefficient ratios can have poles when c0 is near zero.",
    }


def write_tables(folder, cache, fits):
    with (folder/"coefficients.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "parameter", "value_c_over_M0_c0", "status", "local_fisher_sigma",
                         "bootstrap_p16", "bootstrap_median", "bootstrap_p84"])
        for name, result in fits.items():
            cols = result["columns"]
            covariance = result["diagnostics"]["parameter_covariance"]
            sigma = None if covariance is None else np.sqrt(np.maximum(np.diag(covariance), 0))
            for col, parameter in enumerate(PARAMETER_NAMES):
                if col not in cols:
                    row = [0, "fixed_by_truncation", "", "", "", ""]
                elif col == cols[0]:
                    row = [1, "normalization_convention", "", "", "", ""]
                else:
                    j = list(cols).index(col)
                    q = result["bootstrap"]["coefficient_percentiles"][:, j]
                    row = [result["coefficients"][j], "fitted_real_ratio", "" if sigma is None else sigma[j], *q]
                writer.writerow([name, parameter, *row])
            q = result["bootstrap"]["signal_yield_percentiles"]
            writer.writerow([name, "N_signal", result["signal_yield"], "fitted_selected_yield",
                             "" if sigma is None else sigma[0], *q])
    # Also expose the coefficients of x^p used in the theory note, not only
    # the code's dimensionless powers (x/M_D1^2)^p.
    from dpipi import kinematics as kin
    from dpipi.channels import PARAMETERS
    with (folder/"coefficients.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    with (folder/"theory_coefficients.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "parameter", "power_of_x", "value_in_P_over_reference", "units_relative_to_reference",
                         "status", "local_fisher_sigma", "bootstrap_p16", "bootstrap_median", "bootstrap_p84"])
        for row in rows:
            if row["parameter"] == "N_signal":
                continue
            power = PARAMETERS[PARAMETER_NAMES.index(row["parameter"])][1]
            factor = kin.m_D1**(2*power)
            values = ["" if row[key] == "" else float(row[key])/factor for key in
                      ("value_c_over_M0_c0", "local_fisher_sigma", "bootstrap_p16", "bootstrap_median", "bootstrap_p84")]
            writer.writerow([row["model"], row["parameter"], power, values[0],
                             "dimensionless" if power == 0 else f"GeV^-{2*power}", row["status"], *values[1:]])
    fields = ["bin", "low_GeV", "high_GeV", "observed", "fixed_background"]
    for name in fits:
        fields += [name+suffix for suffix in ("_signal", "_total", "_total_boot_p16", "_total_boot_p84", "_signed_deviance_residual")]
    with (folder/"bin_predictions.csv").open("w") as stream:
        writer = csv.writer(stream); writer.writerow(fields)
        for i, n in enumerate(cache["counts"]):
            row = [i+1, cache["edges"][i], cache["edges"][i+1], n, cache["background"][i]]
            for result in fits.values():
                mu = result["mu"][i]
                dev = 2*(mu-n+xlogy(n, n)-xlogy(n, mu))
                row.extend([result["signal"][i], mu, result["bootstrap"]["mean_percentiles"][0, i],
                            result["bootstrap"]["mean_percentiles"][2, i], np.sign(n-mu)*np.sqrt(max(0, dev))])
            writer.writerow(row)
    fine_edges = cache["fine_edges"]
    with (folder/"line_shape.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["low_GeV", "high_GeV", "center_GeV"]+
                        [f"{name}_{suffix}" for name in fits for suffix in ("signal_per_20MeV", "boot_p16", "boot_p84")])
        for i, (a, b) in enumerate(zip(fine_edges[:-1], fine_edges[1:])):
            row = [a, b, (a+b)/2]
            for result in fits.values():
                row.extend(.02/(b-a)*np.array([result["fine_signal"][i],
                                              result["bootstrap"]["fine_signal_percentiles"][0, i],
                                              result["bootstrap"]["fine_signal_percentiles"][2, i]]))
            writer.writerow(row)
    for name, result in fits.items():
        cov = result["diagnostics"]["parameter_covariance"]
        if cov is not None:
            scales = np.sqrt(np.maximum(np.diag(cov), 0))
            corr = cov/scales[:, None]/scales[None, :]
            names = ["N_signal"]+[PARAMETER_NAMES[j]+"/M0_c0" for j in result["columns"][1:]]
            with (folder/f"{name}_local_correlation.csv").open("w") as stream:
                writer = csv.writer(stream); writer.writerow([""]+names)
                writer.writerows([label, *row] for label, row in zip(names, corr))
        with (folder/f"{name}_local_minima.csv").open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(["deviance", "signal_yield", "gradient_norm"]+[PARAMETER_NAMES[j] for j in result["columns"]])
            model = PoissonBasis(cache["matrices"], columns=result["columns"])
            for endpoint in result["local_minima"]:
                raw = model.transform@endpoint["white_amplitude"]
                writer.writerow([endpoint["deviance"], endpoint["signal_yield"], endpoint["gradient_norm"], *(raw/raw[0])])


def plot_results(folder, cache, fits, draws):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150, "savefig.dpi": 180})
    edges, n, bg = cache["edges"], cache["counts"], cache["background"]
    centers = (edges[:-1]+edges[1:])/2
    low = np.where(n > 0, .5*chi2.ppf(.158655254, 2*np.maximum(n, 1)), 0)
    high = .5*chi2.ppf(.841344746, 2*(n+1))
    colors = {"full": "#b54734", "reduced": "#137a82"}
    labels = {"full": "12 real directions", "reduced": "3 real directions"}
    fig, (ax, residual) = plt.subplots(2, 1, figsize=(9, 7), sharex=True,
                                     gridspec_kw={"height_ratios": [3, 1], "hspace": .06})
    ax.stairs(bg, edges, fill=True, color="#c4d5e7", label="Fixed digitized background")
    ax.errorbar(centers, n, yerr=[n-low, high-n], fmt="o", color="#222222", markersize=4,
                linewidth=1, capsize=2, label="Belle counts (68% Garwood intervals)", zorder=5)
    for name, result in fits.items():
        color = colors[name]
        band = result["bootstrap"]["mean_percentiles"]
        if name == "full":
            ax.stairs(band[2], edges, baseline=band[0], fill=True, color=color, alpha=.13,
                      label="Full fit: 16-84% bootstrap spread")
        ax.stairs(result["mu"], edges, color=color, linewidth=1.8,
                  linestyle="-" if name == "full" else "--", label=labels[name]+" + background")
        mu = result["mu"]
        terms = 2*(mu-n+xlogy(n, n)-xlogy(n, mu))
        residual.plot(centers, np.sign(n-mu)*np.sqrt(np.maximum(terms, 0)), "o-", color=color,
                      linewidth=.8, markersize=3)
    ax.set_ylabel("Events / 20 MeV")
    ax.set_title("Belle 2005 dipion mass: exploratory KT fit", loc="left", weight="bold")
    ax.legend(fontsize=9, ncol=1, frameon=False)
    ax.set_ylim(bottom=0); ax.grid(axis="y", alpha=.15)
    residual.axhline(0, color="#777777", linewidth=.8)
    residual.axhline(2, color="#aaaaaa", linewidth=.6, linestyle=":")
    residual.axhline(-2, color="#aaaaaa", linewidth=.6, linestyle=":")
    residual.set_ylabel("Signed deviance\nresidual", fontsize=9)
    residual.set_xlabel(r"$m(\pi^+\pi^-)$ [GeV]")
    residual.set_xlim(edges[0], edges[-1]); residual.grid(axis="y", alpha=.15)
    fig.text(.10, .015, "Fixed background; flat efficiency; real coefficients; finite KT regulator 0.04 GeV$^2$.", fontsize=9, color="#555555")
    fig.subplots_adjust(left=.1, right=.97, top=.93, bottom=.11)
    fig.savefig(folder/"line_shape.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    fe = cache["fine_edges"]
    for name, result in fits.items():
        factor = .02/np.diff(fe)
        band = result["bootstrap"]["fine_signal_percentiles"]
        ax.stairs(band[2]*factor, fe, baseline=band[0]*factor, fill=True, color=colors[name], alpha=.13)
        ax.plot((fe[:-1]+fe[1:])/2, result["fine_signal"]*factor, color=colors[name], label=labels[name])
    ax.set(xlabel=r"$m(\pi^+\pi^-)$ [GeV]", ylabel="Signal events / 20 MeV", xlim=(.25, .55), ylim=(0, None))
    ax.set_title("Fitted signal line shapes after the D* veto", loc="left", weight="bold")
    ax.legend(frameon=False); ax.grid(alpha=.15)
    fig.text(.12, .02, "Shading: 16-84% bootstrap estimator spread, conditional on the fitted model.", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig(folder/"signal_line_shape.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for name, result in fits.items():
        eig = result["diagnostics"]["fisher_eigenvalues"]
        axes[0].semilogy(np.arange(1, len(eig)+1), eig, "o-", markersize=3, color=colors[name], label=labels[name])
        axes[1].hist(draws[name]["deviances"], bins=25, density=True, histtype="step", color=colors[name])
        axes[1].axvline(result["deviance"], color=colors[name], linestyle="--")
        endpoints = result["start_results"]
        axes[2].plot(np.arange(len(endpoints)), [p["deviance"] for p in endpoints], ".", color=colors[name], alpha=.5)
    axes[0].set(xlabel="Ordered direction", ylabel="Fisher eigenvalue (white coordinates)", title="Parameter information")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set(xlabel="Refitted Poisson deviance", ylabel="Bootstrap density", title="Goodness-of-fit calibration")
    axes[2].set(xlabel="Starting point", ylabel="Final Poisson deviance", title="Multiple starting points")
    for ax in axes: ax.grid(alpha=.15)
    fig.tight_layout(); fig.savefig(folder/"diagnostics.png"); plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--starts", type=int, default=128)
    parser.add_argument("--bootstrap-starts", type=int, default=12)
    parser.add_argument("--seed", type=int, default=24202005)
    parser.add_argument("--reuse", action="store_true", help="Replot and summarize saved central fits and bootstrap draws.")
    args = parser.parse_args(argv)
    if args.bootstrap < 2:
        parser.error("--bootstrap must be at least 2.")
    with np.load(args.cache, allow_pickle=False) as data:
        cache = {key: data[key].copy() for key in data.files}
    args.output.mkdir(parents=True, exist_ok=True)
    cache_hash = hashlib.sha256(args.cache.read_bytes()).hexdigest()
    if args.reuse:
        previous = json.loads((args.output/"fit_results.json").read_text())
        if previous["cache_sha256"] != cache_hash:
            raise ValueError("Saved fits use a different cache. Refit instead of reusing them.")
        args.seed = previous["seed"]
        args.starts = previous["starts"]
        args.bootstrap_starts = previous["bootstrap_starts"]
    fits, draws = {}, {}
    for offset, (name, columns) in enumerate(MODELS.items()):
        model = PoissonBasis(cache["matrices"], columns=columns)
        result_path = args.output/f"{name}_central.json"
        if args.reuse:
            result = json.loads(result_path.read_text())
            def restore(x):
                if isinstance(x, dict): return {k: restore(v) for k, v in x.items()}
                if isinstance(x, list) and (not x or not isinstance(x[0], (dict, str))): return np.array(x)
                if isinstance(x, list): return [restore(v) for v in x]
                return x
            result = restore(result)
        else:
            result = fit_poisson_basis(model, cache["counts"], cache["background"],
                                       starts=args.starts, seed=args.seed+offset)
            write_json(result_path, result)
        print(f"{name}: D={result['deviance']:.6f}, Nsig={result['signal_yield']:.4f}, success={result['success']}", flush=True)
        output = args.output/f"{name}_bootstrap.npz"
        if args.reuse:
            with np.load(output, allow_pickle=False) as data:
                arrays = {key: data[key].copy() for key in data.files}
        else:
            arrays = bootstrap(model, result, cache["counts"], cache["background"], cache["fine_matrices"],
                               args.bootstrap, args.bootstrap_starts, args.seed+1000*(offset+1), output)
        result["bootstrap"] = summarize_bootstrap(arrays, result)
        result["fine_signal"] = predict_fine(cache["fine_matrices"], model, result["white_amplitude"])
        result["nominal_ndof"] = int(np.count_nonzero(result["mu"] > 0)-len(columns))
        result["nominal_chi2_p_value"] = float(chi2.sf(result["deviance"], result["nominal_ndof"]))
        fits[name], draws[name] = result, arrays
    report = {"status": "Exploratory finite-regulator fit, not final physical subtraction constants",
              "cache": str(args.cache.resolve()), "cache_sha256": cache_hash,
              "metadata": json.loads(str(cache["metadata"])), "seed": args.seed,
              "starts": args.starts, "bootstrap_starts": args.bootstrap_starts,
              "counts_total": int(cache["counts"].sum()), "fixed_background_total": float(cache["background"].sum()),
              "polynomial_convention": "P_i(x)=sum c_i,p*(x/M_D1^2)^p; reported c/M0_c0; all coefficients real",
              "fits": fits}
    correction_path = args.output.parent/"reduced_bootstrap_refit_correction.json"
    if args.reuse and correction_path.exists():
        report["bootstrap_optimizer_correction"] = json.loads(correction_path.read_text())
        fits["reduced"]["bootstrap"]["additional_refit_starts"] = 64
        fits["reduced"]["bootstrap"]["additional_refit_record"] = str(correction_path.resolve())
    write_json(args.output/"fit_results.json", report)
    write_tables(args.output, cache, fits)
    plot_results(args.output, cache, fits, draws)
    print(args.output.resolve(), flush=True)


if __name__ == "__main__":
    main()

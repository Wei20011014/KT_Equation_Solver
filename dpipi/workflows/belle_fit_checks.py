"""Compare saved numerical alternatives for the exploratory Belle fit."""

import argparse
import json
from pathlib import Path

import numpy as np

from dpipi.experimental_fitting import PoissonBasis, fit_poisson_basis, poisson_deviance
from dpipi.paths import OUTPUT_DIR
from dpipi.workflows.belle_fit_analysis import write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUTPUT_DIR / "belle_2005_fit")
    args = parser.parse_args(argv)
    root = args.folder
    central = np.load(root/"preliminary/mass_cache.npz", allow_pickle=False)
    fits = json.loads((root/"preliminary/fit_results.json").read_text())["fits"]
    checks = {}
    for label in ("quadrature_check", "grid128_check"):
        candidate = np.load(root/label/"mass_cache.npz", allow_pickle=False)
        checks[label] = {"metadata": json.loads(str(candidate["metadata"])), "models": {}}
        for name, result in fits.items():
            columns = result["columns"]
            reference = PoissonBasis(central["matrices"], columns=columns)
            other = PoissonBasis(candidate["matrices"], columns=columns)
            fixed = other.from_coefficients(result["coefficients"], result["signal_yield"])
            signal, _ = other.signal_and_jacobian(fixed)
            mu = signal+central["background"]
            refit = fit_poisson_basis(other, central["counts"], central["background"],
                                     starts=64, seed=640256, initial={
                                         "coefficients": result["coefficients"], "signal_yield": result["signal_yield"]})
            difference = candidate["matrices"][:, columns][:, :, columns].real-reference.raw_matrices
            whitened = np.einsum("ia,bij,jc->bac", reference.transform, difference, reference.transform)
            checks[label]["models"][name] = {
                "max_abs_bin_matrix_difference_in_reference_white_coordinates": float(np.max(abs(np.linalg.eigvalsh(whitened)))),
                "fixed_coefficients_max_bin_event_shift": float(np.max(abs(mu-np.array(result["mu"])))),
                "fixed_coefficients_deviance": poisson_deviance(central["counts"], mu),
                "refit_deviance": refit["deviance"], "refit_signal_yield": refit["signal_yield"],
                "refit_coefficients": refit["coefficients"], "refit_success": refit["success"],
                "refit_max_bin_event_shift": float(np.max(abs(refit["mu"]-result["mu"]))),
                "refit_deviance_change": refit["deviance"]-result["deviance"],
            }
    for name in ("full_check", "reduced_check", "reference_zero_profile", "reduced_reference_zero_profile", "bootstrap_optimizer_audit"):
        path = root/(name+".json")
        if path.exists():
            checks[name] = json.loads(path.read_text())
    checks["interpretation"] = "Quadrature and fixed-epsilon grid comparisons only. These are not a physical epsilon extrapolation or experimental systematic errors."
    write_json(root/"preliminary/numerical_checks.json", checks)
    for label in ("quadrature_check", "grid128_check"):
        for name, values in checks[label]["models"].items():
            print(label, name, "fixed bin shift", values["fixed_coefficients_max_bin_event_shift"],
                  "refit D", values["refit_deviance"], flush=True)


if __name__ == "__main__":
    main()

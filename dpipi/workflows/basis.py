"""Compute the twelve KT subtraction directions; optionally compare resolutions."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

from dpipi.paths import OUTPUT_DIR
from dpipi.basis import BasisResult, BasisSystem, Settings
from dpipi.validation import compare, compare_form_factors, compare_amplitudes, sampled_rank


def run(settings, path):
    start = time.perf_counter()
    print(f"Computing {path.name}: {settings}", flush=True)
    result = BasisSystem(settings).solve(lambda message: print(message, flush=True))
    result.diagnostics["elapsed_seconds"] = time.perf_counter()-start
    result.diagnostics["sampled_form_factor_rank"] = sampled_rank(result)
    result.save(path)
    print(json.dumps(result.diagnostics, indent=2), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-size", type=int, default=64)
    parser.add_argument("--angular-points", type=int, default=24)
    parser.add_argument("--epsilon", type=float, default=.04, help="Imaginary parent mass squared, GeV^2")
    parser.add_argument("--phase-points", type=int, default=500)
    parser.add_argument("--refine-contour", action=argparse.BooleanOptionalAction, default=True,
                        help="Resolve cut approaches and D*; angular-points is per panel (tripled near Dpi threshold).")
    parser.add_argument("--refine-resonance", action=argparse.BooleanOptionalAction, default=True,
                        help="Resolve crossed D* endpoint features in the collocation grid.")
    parser.add_argument("--interpolation", choices=("linear", "cubic"), default="cubic")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR/"kt_basis_dstar"/"new_run")
    parser.add_argument("--study", action="store_true")
    args = parser.parse_args(argv)
    settings = Settings(grid_size=args.grid_size, angular_points=args.angular_points,
                        epsilon=args.epsilon, phase_points=args.phase_points,
                        contour_refinement=args.refine_contour, resonance_refinement=args.refine_resonance,
                        density_interpolation=args.interpolation)
    baseline = run(settings, args.output/"basis.npz")
    # Reloading must not depend on pickled Python closures or re-solving KT.
    restored = BasisResult.load(args.output/"basis.npz")
    reload_error = compare(restored, baseline)["max_relative_SVF_change"]
    if reload_error > 1.e-12:
        raise RuntimeError(f"Basis archive round-trip failed: {reload_error}")
    report = {"baseline": baseline.diagnostics, "reload_error": reload_error,
              "ready_for_fitting": False,
              "reason": "The regulator limit and discretization convergence require validation."}
    if args.study:
        cases = {
            "grid_fine": replace(settings, grid_size=2*settings.grid_size),
            "angles_fine": replace(settings, angular_points=2*settings.angular_points),
            "phase_fine": replace(settings, phase_points=2*settings.phase_points),
            "contour_shift": replace(settings, contour_clearance=2*settings.contour_clearance),
            "epsilon_half": replace(settings, epsilon=settings.epsilon/2,
                                     grid_size=2*settings.grid_size,
                                     angular_points=2*settings.angular_points),
        }
        report["comparisons"] = {}
        for name, config in cases.items():
            candidate = run(config, args.output/f"{name}.npz")
            report["comparisons"][name] = compare(baseline, candidate)
            report["comparisons"][name]["form_factors"] = compare_form_factors(baseline, candidate)
            report["comparisons"][name]["physical_amplitudes"] = compare_amplitudes(baseline, candidate)
            print(name, report["comparisons"][name]["max_relative_SVF_change"], flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"validation.json").write_text(json.dumps(report, indent=2)+"\n")
    print(f"Saved {args.output.resolve()}/basis.npz and validation.json", flush=True)


if __name__ == "__main__":
    main()

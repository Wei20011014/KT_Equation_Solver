"""Show the cached toy-fit closure and coefficient scatter."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/dpipi-plot-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dpipi.fitting import BinnedBasis
from dpipi.paths import OUTPUT_DIR


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUTPUT_DIR/"kt_basis_dstar/toy_fit_validated")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR/"kt_basis_dstar/toy_closure.png")
    args = parser.parse_args(argv)
    report = json.loads((args.input/"closure.json").read_text())
    with np.load(args.input/"intensity_cache.npz", allow_pickle=False) as data:
        model = BinnedBasis(data["matrices"]).balanced()[0]
    truth = np.asarray(report["true_balanced_coefficients"])
    experiments = report["pseudo_experiments"]
    first = experiments[0]
    events = int(first["events"])
    probability = model.probabilities(truth)
    counts = np.random.default_rng(first["seed"]).multinomial(events, probability)
    edges = np.asarray(report["s_edges_GeV2"])
    ns, nt = len(edges)-1, len(report["t_edges_GeV2"])-1
    centers = (edges[:-1]+edges[1:])/2
    observed = counts.reshape(ns, nt).sum(axis=1)
    expected = events*probability.reshape(ns, nt).sum(axis=1)
    fitted = events*model.probabilities(first["coefficients"]).reshape(ns, nt).sum(axis=1)
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), layout="constrained")
    axes[0].errorbar(centers, observed, np.sqrt(observed), fmt="o", color=".2", ms=4,
                     label=f"Toy data, seed {first['seed']}")
    axes[0].stairs(expected, edges, color="#2166ac", lw=1.6, label="Injected model")
    axes[0].stairs(fitted, edges, color="#b35806", ls="--", lw=1.6, label="Fit")
    axes[0].set(xlabel=r"$s$ [GeV$^2$]", ylabel="Events per bin", title="Dipion projection of the two-dimensional shape fit")
    axes[0].legend(frameon=False)
    x = np.arange(1, len(truth))
    axes[1].scatter(x, truth[1:], color=".2", marker="D", s=35, label="Injected coefficients")
    for offset, experiment, marker in zip((-.16, 0., .16), experiments, ("o", "s", "^")):
        axes[1].scatter(x+offset, np.asarray(experiment["coefficients"])[1:], s=30, marker=marker,
                        label=f"Fit, seed {experiment['seed']}")
    axes[1].set_yscale("symlog", linthresh=1)
    axes[1].set_xticks(x, report["parameters"][1:], rotation=40, ha="right", fontsize=9)
    axes[1].set(ylabel="Balanced coefficient", title="Point estimates from three independent toy samples; c₀ = 1 fixed")
    axes[1].legend(frameon=False, ncol=2, fontsize=9)
    for ax in axes:
        ax.grid(axis="y", alpha=.18)
    fig.suptitle(f"KT fitting software check: {events:,} events, ε = {report['epsilon_GeV2']:g} GeV²\n"
                 "One ideal unpolarized charge channel; real coefficients; finite-regulator benchmark", fontsize=12)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)
    print(args.output.resolve())


if __name__ == "__main__":
    main()

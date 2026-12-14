"""Plot saved amplitude-convergence comparisons without solving KT."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/dpipi-plot-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dpipi.paths import OUTPUT_DIR


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUTPUT_DIR/"kt_basis_dstar/comparisons")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR/"kt_basis_dstar/convergence.png")
    args = parser.parse_args(argv)
    groups = [
        ("Finite benchmark: ε = 0.04 GeV², linear density interpolation", [
            ("grid_64_128", "Grid 64 → 128"),
            ("grid_128_256", "Grid 128 → 256"),
            ("angles_24_36", "Angular points 24 → 36"),
            ("phase_1400_2800", "Phase grid 1400 → 2800"),
            ("contour_04_08", "Contour clearance 0.04 → 0.08 GeV²")]),
        ("Smaller regulators: cubic density interpolation", [
            ("cubic_grid_64_128", "ε = 0.01: grid 64 → 128"),
            ("cubic_grid_128_256", "ε = 0.01: grid 128 → 256"),
            ("cubic_angles_12_24", "ε = 0.01: angular points 12 → 24"),
            ("cubic_epsilon005_grid_64_128", "ε = 0.005: grid 64 → 128"),
            ("cubic_epsilon_01_005_grid128", "ε: 0.01 → 0.005 at grid 128*")]),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.5), layout="constrained")
    count = 0
    for ax, (title, cases) in zip(axes, groups):
        labels, rows = [], []
        for name, label in cases:
            path = args.input/f"{name}.json"
            if not path.exists():
                continue
            data = json.loads(path.read_text())["amplitudes"]["regions"]
            labels.append(label)
            rows.append([data[region]["maximum_relative_amplitude_change"]
                         for region in ("interior", "Dstar_bands")])
        if not rows:
            ax.set_visible(False)
            continue
        count += len(rows)
        values = np.maximum(np.asarray(rows), 1.e-15)
        for j, (label, marker, offset) in enumerate(
                (("Dalitz interior", "o", -.10), ("Both D* bands", "s", .10))):
            ax.semilogx(values[:, j], np.arange(len(rows))+offset,
                        marker=marker, ms=6, ls="none", label=label)
        ax.set_yticks(np.arange(len(rows)), labels, fontsize=10)
        ax.invert_yaxis()
        ax.margins(y=.15, x=.10)
        ax.set_title(title, loc="left", fontsize=12)
        ax.axvline(.01, color=".5", ls=":", lw=1)
        ax.set_xlabel("Maximum relative amplitude change over 12 basis columns (1% dotted line)")
        ax.grid(axis="x", alpha=.18)
        ax.legend(fontsize=9, loc="best")
    if not count:
        raise ValueError("No comparison reports found.")
    fig.suptitle("KT basis with the updated D* input: convergence is incomplete", fontsize=14)
    fig.supxlabel("*The smaller-ε grids are not converged; their difference mixes grid and regulator effects.",
                  fontsize=9)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)
    print(args.output.resolve())


if __name__ == "__main__":
    main()

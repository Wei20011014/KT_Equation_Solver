"""Plot pi-pi phases and inelasticities, marking fit and extrapolation limits.

Above the Chebyshev map's 2 GeV edge, the raw extrapolation is unreliable.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dpipi.phases import pipi as pps

import argparse
from pathlib import Path
from dpipi.paths import OUTPUT_DIR


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', choices=('I', 'II', 'III'), default='I')
    parser.add_argument('--output', type=Path, default=OUTPUT_DIR/'phase_shifts/pipi_phase_shifts_high_energy.png')
    args = parser.parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    FIT = args.fit

    # Energies in GeV; the 2.25 GeV^2 cutoff is historical, not an active setting.
    S_THRESHOLD = pps.S_THRESHOLD
    SQRT_S_KK = np.sqrt(pps.S_KK)              # 2m_K: S0 elastic-unitarity limit
    SQRT_S_PI_OMEGA = np.sqrt(pps.S_PI_OMEGA)  # m_pi+m_omega: P elastic-unitarity limit
    E_MATCH = pps._E_MATCH                     # 1.4 GeV: low/high-fit matching point
    E_MAP_MAX = pps._E_MAP_MAX                 # 2.0 GeV: Chebyshev map's own edge (x=+1)
    MAX_E_S0 = pps._S0_FITS[FIT].max_energy    # quoted valid range, S0
    MAX_E_P = pps._P_FITS[FIT].max_energy      # quoted valid range, P

    S_CUTOFF = 2.25  # GeV^2

    sqrt_s_th = np.sqrt(S_THRESHOLD)
    sqrt_s = np.linspace(sqrt_s_th * 1.0001, 2.6, 2000)
    s = sqrt_s**2

    delta_00 = np.rad2deg(pps.delta_pipi_00(s, fit=FIT, extrapolate=True))
    delta_11 = np.rad2deg(pps.delta_pipi_11(s, fit=FIT, extrapolate=True))
    eta_00 = pps.eta_pipi_00(s, fit=FIT, extrapolate=True)
    eta_11 = pps.eta_pipi_11(s, fit=FIT, extrapolate=True)

    fig, axes = plt.subplots(3, 1, figsize=(9, 11), sharex=True)

    def mark_scales(ax, labels=False):
        ax.axvline(E_MATCH, color="k", ls="--", lw=1,
                   label="1.4 GeV low/high-fit match" if labels else None)
        ax.axvspan(MAX_E_S0, E_MAP_MAX, color="C0", alpha=0.08)
        ax.axvspan(MAX_E_P, E_MAP_MAX, color="C1", alpha=0.08,
                   label="quoted max_energy -> Chebyshev map edge (phenomenological only)" if labels else None)
        ax.axvline(MAX_E_S0, color="C0", ls="--", lw=1)
        ax.axvline(MAX_E_P, color="C1", ls="--", lw=1)
        ax.axvline(E_MAP_MAX, color="r", ls="-", lw=1.2,
                   label="Chebyshev map edge (2.0 GeV): beyond this, raw extrapolation" if labels else None)
        ax.axvline(np.sqrt(S_CUTOFF), color="green", ls="-.", lw=1.2,
                   label=f"Historical cutoff (sqrt={np.sqrt(S_CUTOFF):.2f} GeV)" if labels else None)

    for ax in axes[:2]:
        ax.plot(sqrt_s, delta_00, label=r"$\delta_0^0$ (S0)", color="C0")
        ax.plot(sqrt_s, delta_11, label=r"$\delta_1^1$ (P)", color="C1")
        mark_scales(ax)
        ax.grid(alpha=0.3)

    ax = axes[0]
    ax.set_ylim(-30, 450)
    ax.set_ylabel("phase shift [deg]\n(zoomed)")
    ax.set_title(f"pi-pi phase shifts, Global Fit {FIT} (Pelaez-Rodas-Ruiz de Elvira)")
    ax.legend(loc="upper left", fontsize=9)

    ax = axes[1]
    ax.set_yscale("symlog", linthresh=10)
    ax.set_ylabel("phase shift [deg]\n(full range, symlog)")

    ax = axes[2]
    ax.plot(sqrt_s, eta_00, label=r"$\eta_0^0$ (S0)", color="C0")
    ax.plot(sqrt_s, eta_11, label=r"$\eta_1^1$ (P)", color="C1")
    mark_scales(ax, labels=True)
    ax.set_ylabel(r"inelasticity $\eta$")
    ax.set_xlabel(r"$\sqrt{s}$ [GeV]")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(args.output, dpi=140)
    plt.close(fig)
    print(f"Saved {args.output}")

    print(f"\n2 m_K threshold:        sqrt(s) = {SQRT_S_KK:.4f} GeV")
    print(f"m_pi + m_omega thresh.: sqrt(s) = {SQRT_S_PI_OMEGA:.4f} GeV")
    print(f"low/high fit match:     sqrt(s) = {E_MATCH:.4f} GeV")
    print(f"S0 quoted max_energy:   sqrt(s) = {MAX_E_S0:.4f} GeV")
    print(f"P  quoted max_energy:   sqrt(s) = {MAX_E_P:.4f} GeV")
    print(f"Chebyshev map edge:     sqrt(s) = {E_MAP_MAX:.4f} GeV  (x=+1; raw polynomial extrapolation beyond this)")
    print(f"Historical cutoff:     sqrt(s) = {np.sqrt(S_CUTOFF):.4f} GeV")

    for label, x0 in [("2.0", 2.0), ("2.2", 2.2), ("2.4", 2.4), ("2.6", 2.6)]:
        d0 = float(pps.delta_pipi_00(x0**2, fit=FIT, extrapolate=True))
        d1 = float(pps.delta_pipi_11(x0**2, fit=FIT, extrapolate=True))
        print(f"  sqrt(s)={label} GeV: delta_00={np.rad2deg(d0):8.2f} deg   delta_11={np.rad2deg(d1):8.2f} deg")


if __name__ == '__main__':
    main()

"""KT calculation, comparison, fitting, and plotting commands."""

import argparse
from importlib import import_module
import sys


COMMANDS = {
    "solve-basis": ("dpipi.workflows.basis", "Compute the twelve retained KT subtraction directions"),
    "compare-bases": ("dpipi.workflows.validation", "Compare saved amplitudes, including both D* bands"),
    "toy-fit": ("dpipi.workflows.toy_fit", "Cache intensities and test a real-coefficient shape fit"),
    "plot-convergence": ("dpipi.plotting.convergence", "Plot saved grid, contour and regulator comparisons"),
    "plot-toy-fit": ("dpipi.plotting.toy_fit", "Plot toy spectra and coefficient-recovery diagnostics"),
    "plot-form-factors": ("dpipi.plotting.form_factors", "Plot reconstructed F_A and F_B basis functions"),
    "plot-svfs": ("dpipi.plotting.svfs", "Plot the nine single-variable functions in each basis"),
    "plot-phases": ("dpipi.plotting.pipi", "Inspect the pi-pi phase-shift inputs"),
    "plot-omnes": ("dpipi.plotting.omnes", "Calculate and plot the six distinct Omnes functions"),
    "plot-pipi-omnes": ("dpipi.plotting.pipi_omnes", "Pi-pi Global Fit I Omnes functions with approximate error bands"),
    "plot-dpi-omnes": ("dpipi.plotting.dpi_omnes", "D-pi S/P Omnes functions, phases, and D* resonance"),
}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="python -m dpipi",
        description="D1 -> D pi pi KT workflow. Existing bases are finite-regulator benchmarks.",
        epilog="Commands:\n"+"\n".join(f"  {name:20} {description}"
                    for name, (_, description) in COMMANDS.items())
               +"\n\nRun python -m dpipi COMMAND --help for command options.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=COMMANDS, help="workflow to run")
    if not args or args[0] in ("-h", "--help"):
        parser.print_help()
        return
    if args[0] not in COMMANDS:
        parser.error(f"unknown command {args[0]!r}")
    module, _ = COMMANDS[args[0]]
    import_module(module).main(args[1:])


if __name__ == "__main__":
    main()

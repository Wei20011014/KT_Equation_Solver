"""Compare two saved bases without solving KT again."""

import argparse
import json
from pathlib import Path

from dpipi.basis import BasisResult
from dpipi.validation import compare, compare_form_factors, compare_amplitudes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    left, right = BasisResult.load(args.baseline), BasisResult.load(args.candidate)
    report = {"baseline": str(args.baseline.resolve()), "candidate": str(args.candidate.resolve()),
              "SVFs": compare(left, right), "form_factors": compare_form_factors(left, right),
              "amplitudes": compare_amplitudes(left, right), "ready_for_fitting": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    for region, checks in report["amplitudes"]["regions"].items():
        print(region, checks["maximum_relative_amplitude_change"])
    print(args.output.resolve())


if __name__ == "__main__":
    main()

"""Published Global Fit I marginal errors, with explicit diagonal approximation.

Source: arXiv:2412.15327v2, Tables 1 (P) and 11 (S0).
The article does not provide a parameter covariance matrix. These errors alone
do not define the authors' correlated fit distribution. Independent Gaussian
sampling here is an approximation, conditional on the fixed masses, pole and
Omnes high-energy prescription. A draw is shared across all energies.
"""

from dataclasses import replace

import numpy as np

from dpipi.phases import pipi


# Only phase-relevant parameters. High-energy epsilon parameters describe eta
# and do not enter the scalar Omnes integral. Pole coordinates are fixed.
ERRORS = {
    "S0": {"B": (.3, 1.1, 2.7, 3.1, 3.7, 4.8), "z0": .028,
           "K": (.28, .16, .16, .06), "d_degrees": (3.7, 0., 0.)},
    "P": {"B": (.05, .013, .04, .08, .10), "mhat_rho": .0012,
          "K": (.003, .0008, .0005, .0003),
          "d_degrees": (.26, .08, .04, .03, .018)},
}


def parameter_specification(wave):
    """Return the central dataclass and flattened (field, index, mean, sd)."""
    central = {"S0": pipi._S0_FITS["I"], "P": pipi._P_FITS["I"]}[wave]
    specification = []
    for field, errors in ERRORS[wave].items():
        value = getattr(central, field)
        if isinstance(errors, tuple):
            specification.extend((field, j, value[j], sd)
                                 for j, sd in enumerate(errors) if sd > 0)
        else:
            specification.append((field, None, value, errors))
    return central, specification


def sample_parameters(wave, count, seed):
    """Generate independent Gaussian parameter draws, without hidden rejection."""
    central, specification = parameter_specification(wave)
    rng = np.random.default_rng(seed)
    standard = rng.standard_normal((count, len(specification)))
    values = np.array([item[2] for item in specification]) + standard * np.array(
        [item[3] for item in specification])
    for row in values:
        changes = {}
        for value, (field, index, _, _) in zip(row, specification):
            if index is None:
                changes[field] = float(value)
            else:
                changes.setdefault(field, list(getattr(central, field)))[index] = float(value)
        changes = {key: tuple(value) if isinstance(value, list) else value
                   for key, value in changes.items()}
        yield replace(central, **changes)

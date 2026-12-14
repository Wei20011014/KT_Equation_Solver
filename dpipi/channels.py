"""Nine SVFs and twelve retained subtraction directions; shared ordering."""

WAVES = ("M0", "M1", "Mtilde1", "D0_half", "D1_half",
         "Dtilde1_half", "D0_threehalf", "D1_threehalf", "Dtilde1_threehalf")
ORDERS = (3, 2, 3, 3, 1, 2, 2, 0, 1)
# Five zero Taylor coefficients; N and R share the same D functions.
FREE_POWERS = ((0, 1, 2), (0, 1), (0, 1, 2), (1, 2), (0,), (1,), (), (), ())
PARAMETERS = tuple((i, p) for i, powers in enumerate(FREE_POWERS) for p in powers)
PARAMETER_NAMES = tuple(f"{WAVES[i]}_c{p}" for i, p in PARAMETERS)

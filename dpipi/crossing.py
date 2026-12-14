"""Crossing matrices: rows are target isospins, columns are source isospins."""

import numpy as np


S_ISOSPIN = ("0", "1")
DPI_ISOSPIN = ("1/2", "3/2")

SQRT6 = np.sqrt(6.0)

C_S_FROM_T = np.array([[SQRT6/3, 2*SQRT6/3], [-2/3, 2/3]])
C_S_FROM_U = np.array([[SQRT6/3, 2*SQRT6/3], [2/3, -2/3]])
C_T_FROM_S = np.array([[SQRT6/6, -1], [SQRT6/6, 1/2]])
C_T_FROM_U = np.array([[-1/3, 4/3], [2/3, 1/3]])
C_U_FROM_S = np.array([[SQRT6/6, 1], [SQRT6/6, -1/2]])
C_U_FROM_T = C_T_FROM_U.copy()

def validate_crossing_matrices(atol=1.0e-14):
    """Check that the forward and inverse crossing matrices are consistent."""
    identity = np.eye(2)
    checks = (
        C_T_FROM_S @ C_S_FROM_T,
        C_U_FROM_S @ C_S_FROM_U,
        C_T_FROM_U @ C_U_FROM_T,
    )
    if not all(np.allclose(value, identity, atol=atol, rtol=0.0) for value in checks):
        raise RuntimeError("The isospin crossing matrices are inconsistent.")
    return True


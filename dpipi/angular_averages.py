"""Form-factor reconstruction and reference S/P angular projections.

Inputs are redefined SVFs: M['0'] has M0, M1, Mtilde1; N and R have
D0, D1, Dtilde1 under isospin keys '1/2' and '3/2'. Values may be constants
or NumPy-compatible callables; missing waves are zero. Contour evaluation
requires analytic callables and explicit lower-rim values when requested.

The active solver in basis.py uses its own finite-regulator projectors.
The reference hat_s/t/u helpers retain known exact-transition and
pseudothreshold limitations (docs/numerical_validation.txt). Reconstruction
is shared with amplitude.py; crossing names are re-exported for compatibility.
"""

from functools import lru_cache

import numpy as np

from dpipi import kinematics as kin


# Re-export the shared objects for existing projector and notebook imports.
from dpipi.crossing import (
    S_ISOSPIN, DPI_ISOSPIN, SQRT6,
    C_S_FROM_T, C_S_FROM_U, C_T_FROM_S, C_T_FROM_U, C_U_FROM_S, C_U_FROM_T,
    validate_crossing_matrices,
)


def _as_real_array(x, name):
    array = np.asarray(x, dtype=float)
    if np.any(~np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite real values.")
    return array


def _as_kinematic_array(x, name):
    """Finite real or complex input; preserve nonzero imaginary parts."""
    array = np.asarray(x)
    if np.iscomplexobj(array) and np.any(np.imag(array) != 0.0):
        if np.any(~np.isfinite(array.real)) or np.any(~np.isfinite(array.imag)):
            raise ValueError(f"{name} must contain only finite values.")
        return array
    return _as_real_array(np.real(array) if np.iscomplexobj(array) else array, name)


def _require_nonzero(x, name, tolerance=1.0e-14):
    if np.any(np.abs(x) <= tolerance):
        raise ValueError(
            f"{name} vanishes at this kinematic endpoint. "
            "Evaluate the angular average at an interior point, for example "
            "threshold + epsilon."
        )


def _component(amplitudes, isospin, wave, x, boundary=None):
    """Evaluate one dictionary entry and broadcast it to the shape of x."""
    x_array = np.asarray(x)

    if amplitudes is None:
        return np.zeros(x_array.shape, dtype=complex)

    channel = amplitudes.get(isospin, {})
    entry = channel.get(wave, 0.0)
    if (
        callable(entry)
        and np.iscomplexobj(x_array)
        and np.any(np.imag(x_array) != 0.0)
        and getattr(entry, "supports_complex_contour", None) is False
    ):
        raise ValueError(
            "A real-grid spline was asked to evaluate a complex hat-function "
            "contour. Supply an analytic M/N/R evaluator from its dispersion "
            "relation instead."
        )
    if callable(entry) and boundary is not None:
        boundary_array = np.broadcast_to(np.asarray(boundary, dtype=int), x_array.shape)
        if hasattr(entry, "evaluate_boundary"):
            value = entry.evaluate_boundary(x_array, boundary_array)
        elif np.any(boundary_array < 0):
            raise ValueError(
                "A lower-rim contour value was requested, but the supplied "
                "amplitude has no evaluate_boundary(x, side) method."
            )
        else:
            value = entry(x_array)
    else:
        value = entry(x_array) if callable(entry) else entry
    value = np.asarray(value, dtype=complex)

    try:
        return np.broadcast_to(value, x_array.shape)
    except ValueError as error:
        raise ValueError(
            f"Amplitude entry amplitudes[{isospin!r}][{wave!r}] returned "
            f"shape {value.shape}, which cannot be broadcast to {x_array.shape}."
        ) from error


def _form_factor_arrays(form_factors, z, boundaries=None):
    F_A, F_B = form_factors(z) if boundaries is None else form_factors(z, boundaries)
    z = np.asarray(z)

    try:
        F_A = np.broadcast_to(np.asarray(F_A, dtype=complex), z.shape)
        F_B = np.broadcast_to(np.asarray(F_B, dtype=complex), z.shape)
    except ValueError as error:
        raise ValueError(
            "The form-factor callback must return F_A and F_B values that "
            "broadcast to the quadrature grid."
        ) from error

    return F_A, F_B


@lru_cache(maxsize=None)
def gauss_legendre_grid(n_points=80):
    """Return Gauss-Legendre nodes and weights on [-1, 1]."""
    if not isinstance(n_points, (int, np.integer)) or n_points < 2:
        raise ValueError("n_points must be an integer greater than or equal to 2.")

    z, weights = np.polynomial.legendre.leggauss(int(n_points))
    return z, weights


def _integrate_on_minus_one_one(values, weights):
    return np.sum(weights * np.asarray(values, dtype=complex))


def _line_quadrature(start, end, n_points):
    """Gauss-Legendre nodes and dx weights on one complex line segment."""
    r, w = gauss_legendre_grid(n_points)
    start = complex(start)
    end = complex(end)
    midpoint = 0.5 * (start + end)
    half_difference = 0.5 * (end - start)
    return midpoint + half_difference * r, half_difference * w


def _concatenate_quadratures(parts):
    return (
        np.concatenate([np.asarray(points, dtype=complex) for points, _ in parts]),
        np.concatenate([np.asarray(weights, dtype=complex) for _, weights in parts]),
    )


def _contour_spec(direct_channel, crossed_source, q):
    """Return (K, C, eta, threshold, q_c, q_a, q_d) for one source."""
    q = float(q)
    key = (direct_channel, crossed_source)

    if direct_channel == "s":
        K = kin.K_s_continued(q)
        C = kin.Sigma - q
        common = (
            K, C, kin.t_threshold,
            kin.s_contour_start_dpi,
            kin.s_parent_lower,
            kin.s_contour_end_dpi,
        )
        if crossed_source == "N":
            return (*common[:2], -1.0, *common[2:])
        if crossed_source == "R":
            return (*common[:2], +1.0, *common[2:])

    if direct_channel in {"t", "u"}:
        K = kin.K_dpi_continued(q)
        if crossed_source == "M":
            C = kin.Sigma - q - kin.Delta_Dpi / q
            return (
                K, C, +1.0, kin.s_threshold,
                kin.dpi_contour_start_pipi,
                kin.dpi_parent_lower,
                kin.dpi_contour_end_pipi,
            )
        expected_dpi_source = "R" if direct_channel == "t" else "N"
        if crossed_source == expected_dpi_source:
            C = kin.Sigma - q + kin.Delta_Dpi / q
            return (
                K, C, -1.0, kin.t_threshold,
                kin.dpi_contour_start_dpi,
                kin.dpi_parent_lower,
                kin.dpi_contour_end_dpi,
            )

    raise ValueError(f"Unsupported direct/source contour pair {key!r}.")


def source_contour_grid(direct_channel, crossed_source, q, n_points=80, return_boundaries=False):
    """Reference source contour: return z nodes, dz weights, and optional rim labels.

    Labels are -1 (lower rim), +1 (upper rim), or 0 (off cut). Between
    q_c and q_a use two opposite rims; between q_a and q_d use a complex
    detour via the threshold as an improper limit. Exact-transition and
    pseudothreshold limitations are preserved; use basis.py for production.
    """
    q = float(q)
    if not np.isfinite(q):
        raise ValueError("The direct Mandelstam variable must be finite.")
    K, C, eta, x_threshold, q_c, q_a, q_d = _contour_spec(direct_channel, crossed_source, q)
    endpoint_tolerance = 1.0e-12 * max(1.0, abs(q_a), abs(q_d))
    if abs(q - q_a) <= endpoint_tolerance:
        raise ValueError(
            "Do not evaluate a hat function exactly at its direct-channel "
            "pseudo-threshold; use a one-sided limit."
        )

    if not (q_c < q < q_d):
        z, weights = gauss_legendre_grid(n_points)
        if q < q_c:
            boundaries = np.ones(z.shape, dtype=int)
        else:
            boundaries = np.zeros(z.shape, dtype=int)
        result = z.astype(complex), weights.astype(complex)
        return (*result, boundaries) if return_boundaries else result

    x_minus = 0.5 * (C - K)
    x_plus = 0.5 * (C + K)

    if q < q_a:
        per_piece = max(4, int(np.ceil(n_points / 2)))
        lower_nodes, lower_weights = _line_quadrature(x_minus, x_threshold, per_piece)
        upper_nodes, upper_weights = _line_quadrature(x_threshold, x_plus, per_piece)
        x_nodes, dx_weights = _concatenate_quadratures(
            [(lower_nodes, lower_weights), (upper_nodes, upper_weights)]
        )
        boundaries = np.concatenate([
            -np.ones(lower_nodes.shape, dtype=int), +np.ones(upper_nodes.shape, dtype=int),
        ])
    else:
        per_piece = max(4, int(np.ceil(n_points / 2)))
        x_nodes, dx_weights = _concatenate_quadratures([
            _line_quadrature(x_minus, x_threshold, per_piece),
            _line_quadrature(x_threshold, x_plus, per_piece),
        ])
        boundaries = np.zeros(x_nodes.shape, dtype=int)

    z_nodes = eta * (2.0 * x_nodes - C) / K
    dz_weights = 2.0 * dx_weights / K
    result = z_nodes, dz_weights
    return (*result, boundaries) if return_boundaries else result


def X_s(s):
    """X(s) = sqrt(lambda(s, m_D1^2, m_D^2)) / (2 sqrt(s))."""
    return kin.p_D_s(s)


def X_s_continued(s):
    """X(s) with the parent-recoil sheet from kallen_sqrt_continued."""
    s = _as_kinematic_array(s, "s")
    return kin.kallen_sqrt_continued(s, kin.m_D1, kin.m_D) / (2.0 * np.sqrt(s))


def E_D1_s(s):
    """D1 energy in the crossed s-channel center-of-mass frame."""
    s = _as_kinematic_array(s, "s")
    if not np.iscomplexobj(s) and np.any(s <= 0.0):
        raise ValueError("s must be positive.")
    return (s + kin.m_D1**2 - kin.m_D**2) / (2.0 * np.sqrt(s))


def reduced_kappa_s(s):
    """Reduced s-channel factor X(s) q(s) / m_D1^2."""
    return X_s(s) * kin.q_pi_s(s) / kin.m_D1**2


def reduced_kappa_s_continued(s):
    """Complex-continued reduced_kappa_s; see X_s_continued."""
    return X_s_continued(s) * kin.q_pi_s_continued(s) / kin.m_D1**2


def p_dpi(x):
    """Initial D1-pion momentum in a crossed D-pi channel."""
    x = _as_real_array(x, "D-pi Mandelstam variable")
    if np.any(x <= 0.0):
        raise ValueError("The D-pi Mandelstam variable must be positive.")
    return kin.physical_sqrt(kin.kallen(x, kin.m_D1**2, kin.m_pi**2)) / (2.0 * np.sqrt(x))


def p_dpi_continued(x):
    """D1-pion momentum on the continued parent-recoil sheet."""
    x = _as_kinematic_array(x, "D-pi Mandelstam variable")
    return kin.kallen_sqrt_continued(x, kin.m_D1, kin.m_pi) / (2.0 * np.sqrt(x))


def q_dpi(x):
    """Final D-pion momentum in a crossed D-pi channel."""
    x = _as_real_array(x, "D-pi Mandelstam variable")
    if np.any(x <= 0.0):
        raise ValueError("The D-pi Mandelstam variable must be positive.")
    return kin.physical_sqrt(kin.kallen(x, kin.m_D**2, kin.m_pi**2)) / (2.0 * np.sqrt(x))


def q_dpi_continued(x):
    """D-pion momentum: physical real root, principal root for complex input."""
    x = _as_kinematic_array(x, "D-pi Mandelstam variable")
    if np.iscomplexobj(x):
        return np.sqrt(kin.kallen(x, kin.m_D**2, kin.m_pi**2).astype(complex)) / (2.0 * np.sqrt(x))
    return q_dpi(x)


def E_D1_dpi(x):
    """D1 energy in a crossed D-pi center-of-mass frame."""
    x = _as_kinematic_array(x, "D-pi Mandelstam variable")
    if not np.iscomplexobj(x) and np.any(x <= 0.0):
        raise ValueError("The D-pi Mandelstam variable must be positive.")
    return (x + kin.m_D1**2 - kin.m_pi**2) / (2.0 * np.sqrt(x))


def E_pi_dpi(x):
    """Final-pion energy in a crossed D-pi center-of-mass frame."""
    x = _as_kinematic_array(x, "D-pi Mandelstam variable")
    if not np.iscomplexobj(x) and np.any(x <= 0.0):
        raise ValueError("The D-pi Mandelstam variable must be positive.")
    return (x + kin.m_pi**2 - kin.m_D**2) / (2.0 * np.sqrt(x))


def reduced_kappa_dpi(x):
    """Reduced t/u-channel factor p(x) q(x) / m_D1^2."""
    return p_dpi(x) * q_dpi(x) / kin.m_D1**2


def reduced_kappa_dpi_continued(x):
    """Complex-continued reduced_kappa_dpi; see p_dpi_continued."""
    return p_dpi_continued(x) * q_dpi_continued(x) / kin.m_D1**2


def alpha_dpi(x, z):
    """Alpha factor used in the t- and u-channel reconstruction."""
    x = _as_real_array(x, "D-pi Mandelstam variable")
    z = _as_real_array(z, "D-pi scattering angle")
    p = p_dpi(x)
    _require_nonzero(p, "p_dpi")
    return (p * E_pi_dpi(x) + E_D1_dpi(x) * q_dpi(x) * z) / (p * np.sqrt(x))


def alpha_dpi_continued(x, z):
    """Alpha for complex crossed kinematics and angular contours."""
    x = _as_kinematic_array(x, "D-pi Mandelstam variable")
    z = _as_kinematic_array(z, "D-pi scattering angle")
    p = p_dpi_continued(x)
    _require_nonzero(p, "p_dpi")
    return (p * E_pi_dpi(x) + E_D1_dpi(x) * q_dpi_continued(x) * z) / (p * np.sqrt(x))


def z_s_from_stu(s, t, u):
    """Return z_s = (u - t) / [sqrt(lambda_1 lambda_2) / s]."""
    s, t, u = np.broadcast_arrays(
        _as_real_array(s, "s"), _as_real_array(t, "t"), _as_real_array(u, "u"),
    )
    denominator = (
        kin.physical_sqrt(kin.kallen(s, kin.m_D1**2, kin.m_D**2))
        * kin.physical_sqrt(kin.kallen(s, kin.m_pi**2, kin.m_pi**2))
        / s
    )
    _require_nonzero(denominator, "the z_s denominator")
    return (u - t) / denominator


def z_t_from_stu(s, t, u):
    """Return z_t using the angle convention of ``kinematics.py``."""
    s, t, u = np.broadcast_arrays(
        _as_real_array(s, "s"), _as_real_array(t, "t"), _as_real_array(u, "u"),
    )
    denominator = (
        kin.physical_sqrt(kin.kallen(t, kin.m_D1**2, kin.m_pi**2))
        * kin.physical_sqrt(kin.kallen(t, kin.m_D**2, kin.m_pi**2))
        / t
    )
    _require_nonzero(denominator, "the z_t denominator")
    return (s - u + kin.Delta_Dpi / t) / denominator


def z_u_from_stu(s, t, u):
    """Return z_u using the angle convention of ``kinematics.py``."""
    s, t, u = np.broadcast_arrays(
        _as_real_array(s, "s"), _as_real_array(t, "t"), _as_real_array(u, "u"),
    )
    denominator = (
        kin.physical_sqrt(kin.kallen(u, kin.m_D1**2, kin.m_pi**2))
        * kin.physical_sqrt(kin.kallen(u, kin.m_D**2, kin.m_pi**2))
        / u
    )
    _require_nonzero(denominator, "the z_u denominator")
    return (s - t + kin.Delta_Dpi / u) / denominator


def z_s_from_stu_continued(s, t, u):
    """Inverse s angle with continued roots; accepts complex crossed invariants."""
    s = _as_kinematic_array(s, "s")
    t = _as_kinematic_array(t, "t")
    u = _as_kinematic_array(u, "u")
    s, t, u = np.broadcast_arrays(s, t, u)
    denominator = (
        kin.kallen_sqrt_continued(s, kin.m_D1, kin.m_D)
        * kin.q_pi_s_continued(s) * 2.0
        / np.sqrt(s)
    )
    _require_nonzero(denominator, "the z_s denominator")
    return (u - t) / denominator


def z_t_from_stu_continued(s, t, u):
    """Complex-continued z_t_from_stu; see z_s_from_stu_continued."""
    s = _as_kinematic_array(s, "s")
    t = _as_kinematic_array(t, "t")
    u = _as_kinematic_array(u, "u")
    s, t, u = np.broadcast_arrays(s, t, u)
    denominator = (
        kin.kallen_sqrt_continued(t, kin.m_D1, kin.m_pi)
        * q_dpi_continued(t) * 2.0
        / np.sqrt(t)
    )
    _require_nonzero(denominator, "the z_t denominator")
    return (s - u + kin.Delta_Dpi / t) / denominator


def z_u_from_stu_continued(s, t, u):
    """Complex-continued z_u_from_stu; see z_s_from_stu_continued."""
    s = _as_kinematic_array(s, "s")
    t = _as_kinematic_array(t, "t")
    u = _as_kinematic_array(u, "u")
    s, t, u = np.broadcast_arrays(s, t, u)
    denominator = (
        kin.kallen_sqrt_continued(u, kin.m_D1, kin.m_pi)
        * q_dpi_continued(u) * 2.0
        / np.sqrt(u)
    )
    _require_nonzero(denominator, "the z_u denominator")
    return (s - t + kin.Delta_Dpi / u) / denominator


def reconstruct_s_form_factors(s, t, M, isospin, boundary=None):
    """Direct s-channel pair from M['0'] containing M0, M1, Mtilde1.

    Supply s,t directly; reconstruct u=Sigma-s-t without taking new roots.
    """
    if isospin not in S_ISOSPIN:
        raise ValueError(f"s-channel isospin must be one of {S_ISOSPIN}.")

    s = _as_kinematic_array(s, "s")
    t = _as_kinematic_array(t, "t")

    if isospin == "0":
        M0 = _component(M, "0", "M0", s, boundary=boundary)
        F_A = M0 + 0.0 * t
        F_B = 0.0 * t
        return F_A, F_B

    u = kin.Sigma - s - t
    M1 = _component(M, "0", "M1", s, boundary=boundary)
    Mtilde1 = _component(M, "0", "Mtilde1", s, boundary=boundary)

    F_A = (u - t) / kin.m_D1**2 * M1
    F_B = Mtilde1 + 0.0 * t

    return F_A, F_B


def _reconstruct_dpi(x, s, amplitudes, isospin, channel, boundary):
    if isospin not in DPI_ISOSPIN:
        raise ValueError(f"{channel}-channel isospin must be one of {DPI_ISOSPIN}.")
    x = _as_kinematic_array(x, channel)
    s = _as_kinematic_array(s, "s")
    other = kin.Sigma - x - s
    D0 = _component(amplitudes, isospin, "D0", x, boundary=boundary)
    D1 = _component(amplitudes, isospin, "D1", x, boundary=boundary)
    Dt = _component(amplitudes, isospin, "Dtilde1", x, boundary=boundary)
    cross = (x * (s - other) + kin.Delta_Dpi) / kin.m_D1**4 * D1
    FA = D0 + cross - (kin.Delta_D - 3.0*x) / (2.0*kin.m_D1**2) * Dt
    FB = -D0 - cross + (kin.Delta_D + x) / (2.0*kin.m_D1**2) * Dt
    return FA, FB if channel == "t" else -FB


def reconstruct_t_form_factors(t, s, N, isospin, boundary=None):
    """Direct t-channel pair from D0, D1, Dtilde1 in N[isospin]."""
    return _reconstruct_dpi(t, s, N, isospin, "t", boundary)


def reconstruct_u_form_factors(u, s, R, isospin, boundary=None):
    """Direct u-channel pair; Bose exchange reverses F_B."""
    return _reconstruct_dpi(u, s, R, isospin, "u", boundary)


# Historical removable-limit fallback; not valid for generic singular hats.
_PSEUDOTHRESHOLD_FLOOR = 1.0e-3
_LHOPITAL_STEP_REL = 1.0e-4


def _to_new_M_basis(s, M00, M10, M1perp, old_basis_at=None):
    """Convert reduced helicity waves to the redefined M functions.

    The historical near-pseudothreshold fallback assumes a removable 0/0.
    It is invalid for generic crossed-cut hats; the active solver bypasses it.
    """
    sqrt_s = np.sqrt(complex(s))
    M0 = kin.m_D1**2 / sqrt_s * M00
    Mtilde1 = 3.0 * kin.m_D1 / (kin.sigma_pi_continued(s) * sqrt_s) * M1perp

    lam = complex(kin.kallen(s, kin.m_D1**2, kin.m_D**2))
    if abs(lam) > _PSEUDOTHRESHOLD_FLOOR:
        numerator = (
            3.0 * lam / (4.0 * sqrt_s) * M10
            + (s + kin.m_D1**2 - kin.m_D**2) * Mtilde1
        )
        M1 = kin.m_D1**2 * numerator / lam
    else:
        if old_basis_at is None:
            raise ValueError(
                "s is at a parent-recoil pseudo-threshold and no nearby "
                "evaluator was supplied for the L'Hopital limit."
            )
        M1 = kin.m_D1**2 * _lhopital_ratio(
            s, kin.m_D1**2, kin.m_D**2, lambda s_value: _M_numerator(s_value, old_basis_at),
        )

    return {"M0": M0, "M1": M1, "Mtilde1": Mtilde1}


def _M_numerator(s_value, old_basis_at):
    M00, M10, M1perp = old_basis_at(s_value)
    sqrt_s = np.sqrt(complex(s_value))
    Mtilde1 = 3.0 * kin.m_D1 / (kin.sigma_pi_continued(s_value) * sqrt_s) * M1perp
    lam = complex(kin.kallen(s_value, kin.m_D1**2, kin.m_D**2))
    return 3.0 * lam / (4.0 * sqrt_s) * M10 + (s_value + kin.m_D1**2 - kin.m_D**2) * Mtilde1


def _to_new_D_basis(x, D00, D10, D1perp, old_basis_at=None):
    """Convert reduced helicity waves to the redefined D functions.

    The historical L'Hopital fallback assumes removability; see _to_new_M_basis.
    """
    sqrt_x = np.sqrt(complex(x))
    D0 = -kin.m_D1**2 / (2.0 * sqrt_x) * D00
    Dtilde1 = 3.0 * kin.m_D1**3 / (2.0 * complex(x) * q_dpi_continued(x)) * D1perp

    lam = complex(kin.kallen(x, kin.m_D1**2, kin.m_pi**2))
    if abs(lam) > _PSEUDOTHRESHOLD_FLOOR:
        numerator = (
            -3.0 * kin.m_D1**4 * lam / (8.0 * complex(x) * sqrt_x) * D10
            + kin.m_D1**2 * (x + kin.m_D1**2 - kin.m_pi**2) / 2.0 * Dtilde1
        )
        D1 = numerator / lam
    else:
        if old_basis_at is None:
            raise ValueError(
                "x is at a parent-recoil pseudo-threshold and no nearby "
                "evaluator was supplied for the L'Hopital limit."
            )
        D1 = _lhopital_ratio(
            x, kin.m_D1**2, kin.m_pi**2, lambda x_value: _D_numerator(x_value, old_basis_at),
        )

    return {"D0": D0, "D1": D1, "Dtilde1": Dtilde1}


def _D_numerator(x_value, old_basis_at):
    D00, D10, D1perp = old_basis_at(x_value)
    sqrt_x = np.sqrt(complex(x_value))
    Dtilde1 = 3.0 * kin.m_D1**3 / (2.0 * complex(x_value) * q_dpi_continued(x_value)) * D1perp
    lam = complex(kin.kallen(x_value, kin.m_D1**2, kin.m_pi**2))
    return (
        -3.0 * kin.m_D1**4 * lam / (8.0 * complex(x_value) * sqrt_x) * D10
        + kin.m_D1**2 * (x_value + kin.m_D1**2 - kin.m_pi**2) / 2.0 * Dtilde1
    )


def _lhopital_ratio(x_star, mass_a_sq, mass_b_sq, numerator_at):
    """Central-difference L'Hopital limit of numerator_at(x)/lambda(x,a,b)
    at a simple zero x_star of lambda (eq:pseudothreshold-lhopital)."""
    step = _LHOPITAL_STEP_REL * max(1.0, abs(x_star))
    derivative = (numerator_at(x_star + step) - numerator_at(x_star - step)) / (2.0 * step)
    d_lambda_dx = 2.0 * (x_star - mass_a_sq - mass_b_sq)
    return derivative / d_lambda_dx


def _matrix_combination(matrix, row, source_values):
    F_A = 0.0j
    F_B = 0.0j
    for column, (source_F_A, source_F_B) in enumerate(source_values):
        F_A = F_A + matrix[row, column] * source_F_A
        F_B = F_B + matrix[row, column] * source_F_B
    return F_A, F_B


def crossed_s_from_t_form_factors(s, z_s, N, isospin, boundary=None):
    """The N(t) source contribution to fixed-s-isospin form factors."""
    if isospin not in S_ISOSPIN:
        raise ValueError(f"s-channel isospin must be one of {S_ISOSPIN}.")

    t = kin.t_of_s_z_continued(s, z_s)
    t_values = [
        reconstruct_t_form_factors(t, s, N, source_isospin, boundary=boundary)
        for source_isospin in DPI_ISOSPIN
    ]
    row = S_ISOSPIN.index(isospin)
    return _matrix_combination(C_S_FROM_T, row, t_values)


def crossed_s_from_u_form_factors(s, z_s, R, isospin, boundary=None):
    """The R(u) source contribution to fixed-s-isospin form factors."""
    if isospin not in S_ISOSPIN:
        raise ValueError(f"s-channel isospin must be one of {S_ISOSPIN}.")

    u = kin.u_of_s_z_continued(s, z_s)
    u_values = [
        reconstruct_u_form_factors(u, s, R, source_isospin, boundary=boundary)
        for source_isospin in DPI_ISOSPIN
    ]
    row = S_ISOSPIN.index(isospin)
    return _matrix_combination(C_S_FROM_U, row, u_values)


def crossed_s_form_factors(s, z_s, N, R, isospin):
    """Crossed t+u contribution on a common (normally undeformed) z path."""
    F_A_t, F_B_t = crossed_s_from_t_form_factors(s, z_s, N, isospin)
    F_A_u, F_B_u = crossed_s_from_u_form_factors(s, z_s, R, isospin)
    return F_A_t + F_A_u, F_B_t + F_B_u


def crossed_t_from_s_form_factors(t, z_t, M, isospin, boundary=None):
    """The M(s) source contribution to fixed-t-isospin form factors."""
    if isospin not in DPI_ISOSPIN:
        raise ValueError(f"t-channel isospin must be one of {DPI_ISOSPIN}.")

    s = kin.s_of_t_z_continued(t, z_t)
    s_values = [
        reconstruct_s_form_factors(s, t, M, source_isospin, boundary=boundary)
        for source_isospin in S_ISOSPIN
    ]
    row = DPI_ISOSPIN.index(isospin)
    return _matrix_combination(C_T_FROM_S, row, s_values)


def crossed_t_from_u_form_factors(t, z_t, R, isospin, boundary=None):
    """The R(u) source contribution to fixed-t-isospin form factors."""
    if isospin not in DPI_ISOSPIN:
        raise ValueError(f"t-channel isospin must be one of {DPI_ISOSPIN}.")

    u = kin.u_of_t_z_continued(t, z_t)
    s = kin.Sigma - t - u
    u_values = [
        reconstruct_u_form_factors(u, s, R, source_isospin, boundary=boundary)
        for source_isospin in DPI_ISOSPIN
    ]
    row = DPI_ISOSPIN.index(isospin)
    return _matrix_combination(C_T_FROM_U, row, u_values)


def crossed_t_form_factors(t, z_t, M, R, isospin):
    """Crossed s+u contribution on a common (normally undeformed) z path."""
    F_A_s, F_B_s = crossed_t_from_s_form_factors(t, z_t, M, isospin)
    F_A_u, F_B_u = crossed_t_from_u_form_factors(t, z_t, R, isospin)
    return F_A_s + F_A_u, F_B_s + F_B_u


def crossed_u_from_s_form_factors(u, z_u, M, isospin, boundary=None):
    """The M(s) source contribution to fixed-u-isospin form factors."""
    if isospin not in DPI_ISOSPIN:
        raise ValueError(f"u-channel isospin must be one of {DPI_ISOSPIN}.")

    s = kin.s_of_u_z_continued(u, z_u)
    t = kin.Sigma - u - s
    s_values = [
        reconstruct_s_form_factors(s, t, M, source_isospin, boundary=boundary)
        for source_isospin in S_ISOSPIN
    ]
    row = DPI_ISOSPIN.index(isospin)
    return _matrix_combination(C_U_FROM_S, row, s_values)


def crossed_u_from_t_form_factors(u, z_u, N, isospin, boundary=None):
    """The N(t) source contribution to fixed-u-isospin form factors."""
    if isospin not in DPI_ISOSPIN:
        raise ValueError(f"u-channel isospin must be one of {DPI_ISOSPIN}.")

    t = kin.t_of_u_z_continued(u, z_u)
    s = kin.Sigma - u - t
    t_values = [
        reconstruct_t_form_factors(t, s, N, source_isospin, boundary=boundary)
        for source_isospin in DPI_ISOSPIN
    ]
    row = DPI_ISOSPIN.index(isospin)
    return _matrix_combination(C_U_FROM_T, row, t_values)


def crossed_u_form_factors(u, z_u, M, N, isospin):
    """Crossed s+t contribution on a common (normally undeformed) z path."""
    F_A_s, F_B_s = crossed_u_from_s_form_factors(u, z_u, M, isospin)
    F_A_t, F_B_t = crossed_u_from_t_form_factors(u, z_u, N, isospin)
    return F_A_s + F_A_t, F_B_s + F_B_t


def _projection_grid(n_points, z_nodes, z_weights, z_boundaries):
    if z_nodes is None and z_weights is None:
        if z_boundaries is not None:
            raise ValueError("z_boundaries requires explicit z_nodes and z_weights.")
        z, weights = gauss_legendre_grid(n_points)
        return z, weights, None
    if z_nodes is None or z_weights is None:
        raise ValueError("z_nodes and z_weights must be supplied together.")
    z = np.asarray(z_nodes, dtype=complex)
    weights = np.asarray(z_weights, dtype=complex)
    if z.ndim != 1 or weights.ndim != 1 or z.shape != weights.shape:
        raise ValueError("z_nodes and z_weights must be matching 1D arrays.")
    if np.any(~np.isfinite(z.real)) or np.any(~np.isfinite(z.imag)):
        raise ValueError("z_nodes must be finite.")
    if np.any(~np.isfinite(weights.real)) or np.any(~np.isfinite(weights.imag)):
        raise ValueError("z_weights must be finite.")
    if z_boundaries is None:
        boundaries = None
    else:
        boundaries = np.asarray(z_boundaries, dtype=int)
        if boundaries.ndim != 1 or boundaries.shape != z.shape:
            raise ValueError("z_boundaries must match the one-dimensional quadrature grid.")
        if np.any(~np.isin(boundaries, (-1, 0, +1))):
            raise ValueError("z_boundaries entries must be -1, 0, or +1.")
    return z, weights, boundaries


def project_s_sp(s, form_factors, n_points=80, z_nodes=None, z_weights=None, z_boundaries=None):
    """Reduced s-channel S/P projections with continued kinematic factors."""
    s = float(_as_real_array(s, "s"))
    z, weights, boundaries = _projection_grid(n_points, z_nodes, z_weights, z_boundaries)
    F_A, F_B = _form_factor_arrays(form_factors, z, boundaries)

    X = X_s_continued(s)
    sigma = kin.sigma_pi_continued(s)
    kappa = reduced_kappa_s_continued(s)
    _require_nonzero(X, "X_s")
    _require_nonzero(kappa, "reduced_kappa_s")

    root_s = np.sqrt(s)
    H_0 = root_s / kin.m_D1**2 * (X * F_A - E_D1_s(s) * sigma * z * F_B)
    transverse_projection_integrand = root_s * sigma / kin.m_D1 * (1.0 - z**2) * F_B

    return {
        "S0": _integrate_on_minus_one_one(H_0, weights) / (2.0 * X),
        "P0": _integrate_on_minus_one_one(z * H_0, weights) / (2.0 * X * kappa),
        "Pperp": _integrate_on_minus_one_one(transverse_projection_integrand, weights) / 4.0,
    }


def _project_dpi_sp(x, form_factors, n_points, z_nodes, z_weights, z_boundaries, channel):
    x = float(_as_real_array(x, channel))
    z, weights, boundaries = _projection_grid(n_points, z_nodes, z_weights, z_boundaries)
    FA, FB = _form_factor_arrays(form_factors, z, boundaries)
    p, q = p_dpi_continued(x), q_dpi_continued(x)
    kappa = reduced_kappa_dpi_continued(x)
    _require_nonzero(p, "p_dpi")
    _require_nonzero(kappa, "reduced_kappa_dpi")
    plus, minus = FA + FB, FA - FB
    if channel == "u":
        plus, minus = minus, plus
    H0 = ((p*E_pi_dpi(x) + E_D1_dpi(x)*q*z)*plus
          - p*np.sqrt(x)*minus) / kin.m_D1**2
    transverse = q/kin.m_D1 * (1.0-z**2) * plus
    return {
        "S0": _integrate_on_minus_one_one(H0, weights) / (2.0*p),
        "P0": _integrate_on_minus_one_one(z*H0, weights) / (2.0*p*kappa),
        "Pperp": _integrate_on_minus_one_one(transverse, weights) / 4.0,
    }


def project_t_sp(t, form_factors, n_points=80, z_nodes=None, z_weights=None, z_boundaries=None):
    """Reduced t-channel S/P projections; weights include the contour Jacobian."""
    return _project_dpi_sp(t, form_factors, n_points, z_nodes, z_weights, z_boundaries, "t")


def project_u_sp(u, form_factors, n_points=80, z_nodes=None, z_weights=None, z_boundaries=None):
    """Reduced u-channel S/P projections, with the crossed F_B sign."""
    return _project_dpi_sp(u, form_factors, n_points, z_nodes, z_weights, z_boundaries, "u")


def _vectorize_nested_hat(x, scalar_function):
    x = _as_real_array(x, "Mandelstam variable")
    if x.ndim == 0:
        return scalar_function(float(x))

    first = scalar_function(float(x.flat[0]))
    result = {
        isospin: {wave: np.empty(x.shape, dtype=complex) for wave in waves}
        for isospin, waves in first.items()
    }

    for index in np.ndindex(x.shape):
        local = first if index == tuple(0 for _ in x.shape) else scalar_function(float(x[index]))
        for isospin, waves in local.items():
            for wave, value in waves.items():
                result[isospin][wave][index] = value

    return result


def _sum_projected_sources(*sources):
    keys = sources[0].keys()
    return {key: sum(source[key] for source in sources) for key in keys}


def _project_sources(target, x, sources, projector, isospins, n_points):
    """Project each source on its own contour before adding the results."""
    grids = [source_contour_grid(target, name, x, n_points, return_boundaries=True)
             for name, _, _ in sources]
    result = {}
    for iso in isospins:
        parts = []
        for (_, amplitudes, reconstruct), (z, w, side) in zip(sources, grids):
            def form_factors(z, side, amplitudes=amplitudes, reconstruct=reconstruct):
                return reconstruct(x, z, amplitudes, iso, boundary=side)
            parts.append(projector(x, form_factors, n_points=n_points,
                                   z_nodes=z, z_weights=w, z_boundaries=side))
        result[iso] = _sum_projected_sources(*parts)
    return result


def hat_s(s, N, R, n_points=80):
    """Reference s hats: {'0': {'M0', 'M1', 'Mtilde1'}}; see module limitations."""
    sources = (("N", N, crossed_s_from_t_form_factors),
               ("R", R, crossed_s_from_u_form_factors))
    def old_basis(x):
        values = _project_sources("s", x, sources, project_s_sp, S_ISOSPIN, n_points)
        return values["0"]["S0"], values["1"]["P0"], values["1"]["Pperp"]
    def scalar(x):
        return {"0": _to_new_M_basis(x, *old_basis(x), old_basis)}
    return _vectorize_nested_hat(s, scalar)


def _hat_dpi(x, M, D, n_points, channel):
    if channel == "t":
        sources = (("M", M, crossed_t_from_s_form_factors),
                   ("R", D, crossed_t_from_u_form_factors))
        projector = project_t_sp
    else:
        sources = (("M", M, crossed_u_from_s_form_factors),
                   ("N", D, crossed_u_from_t_form_factors))
        projector = project_u_sp
    def old_basis(value):
        return _project_sources(channel, value, sources, projector, DPI_ISOSPIN, n_points)
    def old_basis_at(iso, value):
        values = old_basis(value)[iso]
        return values["S0"], values["P0"], values["Pperp"]
    def scalar(value):
        old = old_basis(value)
        return {iso: _to_new_D_basis(value, old[iso]["S0"], old[iso]["P0"],
                                    old[iso]["Pperp"],
                                    lambda q, iso=iso: old_basis_at(iso, q))
                for iso in DPI_ISOSPIN}
    return _vectorize_nested_hat(x, scalar)


def hat_t(t, M, R, n_points=80):
    """Reference t hats for I=1/2,3/2; see module limitations."""
    return _hat_dpi(t, M, R, n_points, "t")


def hat_u(u, M, N, n_points=80):
    """Reference u hats for I=1/2,3/2; see module limitations."""
    return _hat_dpi(u, M, N, n_points, "u")


__all__ = [
    'S_ISOSPIN', 'DPI_ISOSPIN', 'C_S_FROM_T',
    'C_S_FROM_U', 'C_T_FROM_S', 'C_T_FROM_U',
    'C_U_FROM_S', 'C_U_FROM_T', 'gauss_legendre_grid',
    'source_contour_grid', 'X_s', 'X_s_continued',
    'E_D1_s', 'reduced_kappa_s', 'reduced_kappa_s_continued',
    'p_dpi', 'p_dpi_continued', 'q_dpi',
    'q_dpi_continued', 'E_D1_dpi', 'E_pi_dpi',
    'reduced_kappa_dpi', 'reduced_kappa_dpi_continued', 'alpha_dpi',
    'alpha_dpi_continued', 'z_s_from_stu', 'z_t_from_stu',
    'z_u_from_stu', 'z_s_from_stu_continued', 'z_t_from_stu_continued',
    'z_u_from_stu_continued', 'reconstruct_s_form_factors', 'reconstruct_t_form_factors',
    'reconstruct_u_form_factors', 'crossed_s_from_t_form_factors', 'crossed_s_from_u_form_factors',
    'crossed_s_form_factors', 'crossed_t_from_s_form_factors', 'crossed_t_from_u_form_factors',
    'crossed_t_form_factors', 'crossed_u_from_s_form_factors', 'crossed_u_from_t_form_factors',
    'crossed_u_form_factors', 'project_s_sp', 'project_t_sp',
    'project_u_sp', 'hat_s', 'hat_t',
    'hat_u', 'validate_crossing_matrices',
]

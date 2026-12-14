"""Pi-pi S0 and P Global Fits I–III; Fit I is the default.

Inputs are scalar or array Mandelstam s in GeV**2; phases are in radians.
Parameters: Pelaez, Raban and Ruiz de Elvira, arXiv:2412.15327v2.
S0 formula: arXiv:1907.13162v2 with EPJC 84 (2024) 1220 corrections.

Above 1.4 GeV the fits are phenomenological continuations, not elastic
approximations. Elastic Omnes use is restricted below 2*m_K (S0) or
m_pi+m_omega (P). Evaluation beyond the quoted fit range requires
extrapolate=True. A dense ordered reference grid fixes the phase branches.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial
from typing import Callable

import numpy as np
from scipy.interpolate import PchipInterpolator


# Units and fit range

M_PI = 0.13957
M_K = 0.4957
M_OMEGA = 0.78266

S_THRESHOLD = (2.0 * M_PI) ** 2
S_KK = (2.0 * M_K) ** 2
S_PI_OMEGA = (M_PI + M_OMEGA) ** 2
S_MATCH = 1.4**2

_E_MATCH = 1.4
_E_MAP_MAX = 2.0
_UPPER_RIM = 1.0e-14j
_PHASE_GRID_SIZE = 20001


@dataclass(frozen=True)
class _S0Parameters:
    B: tuple[float, ...]
    z0: float
    K: tuple[float, ...]
    sqrt_sp: complex
    d_degrees: tuple[float, float, float]
    epsilon_high: tuple[float, float, float]
    max_energy: float = 1.8


@dataclass(frozen=True)
class _PParameters:
    B: tuple[float, ...]
    mhat_rho: float
    K: tuple[float, ...]
    d_degrees: tuple[float, float, float, float, float]
    epsilon_high: tuple[float, float, float]
    max_energy: float = 1.8


_S0_FITS = {
    "I": _S0Parameters(
        B=(11.4, -0.6, 18.6, -6.7, -20.2, 5.6),
        z0=0.137,
        K=(5.04, -4.36, -0.05, -0.28),
        sqrt_sp=0.996 - 0.025j,
        d_degrees=(-11.9, 0.0, 0.0),
        epsilon_high=(13.7, 0.0, 0.0),
    ),
    "II": _S0Parameters(
        B=(12.1, -1.4, 14.8, -4.9, -18.9, 0.5),
        z0=0.137,
        K=(5.02, -4.71, 0.01, -0.36),
        sqrt_sp=0.996 - 0.025j,
        d_degrees=(-11.1, 0.0, 0.0),
        epsilon_high=(81.7, -183.8, -51.0),
    ),
    "III": _S0Parameters(
        B=(11.9, -1.0, 16.5, -5.3, -22.7, 5.6),
        z0=0.137,
        K=(5.28, -4.64, 0.18, -0.37),
        sqrt_sp=0.996 - 0.025j,
        d_degrees=(73.3, 27.4, -0.27),
        epsilon_high=(171.7, -1041.0, 1678.0),
    ),
}


_P_FITS = {
    "I": _PParameters(
        B=(1.11, -0.833, 0.80, 2.74, -1.82),
        mhat_rho=0.7707,
        K=(0.3960, -0.5825, 0.2616, -0.0120),
        d_degrees=(-64.64, -46.95, -31.14, -10.82, -0.928),
        epsilon_high=(-0.026, 0.321, 0.131),
        max_energy=1.85,
    ),
    "II": _PParameters(
        B=(1.20, -1.193, 1.47, 3.17, -2.71),
        mhat_rho=0.7697,
        K=(0.4475, -0.6936, 0.3529, -0.0459),
        d_degrees=(0.3, 0.61, 0.0, 0.0, 0.0),
        epsilon_high=(-0.190, -0.024, 0.0033),
    ),
    "III": _PParameters(
        B=(1.18, -1.144, 1.30, 3.26, -2.72),
        mhat_rho=0.7696,
        K=(0.4638, -0.6850, 0.3151, -0.0223),
        d_degrees=(0.6, 0.22, 0.0, 0.0, 0.0),
        epsilon_high=(-0.282, -0.067, -0.0171),
    ),
}


# Small numerical helpers

def _fit_name(fit: str) -> str:
    name = str(fit).strip().upper()
    if name not in _S0_FITS:
        raise ValueError("fit must be 'I', 'II', or 'III'.")
    return name


def _real_input(s, tolerance: float = 1.0e-9) -> tuple[np.ndarray, bool]:
    array = np.asarray(s, dtype=float)
    scalar = array.ndim == 0
    if not np.all(np.isfinite(array)):
        raise ValueError("s must contain only finite real values.")
    if np.any(array < S_THRESHOLD - tolerance):
        raise ValueError(
            f"pi-pi phases are defined here only for s >= {S_THRESHOLD:.8g} GeV^2."
        )
    # Quadrature nodes may fall just below threshold through roundoff.
    return np.clip(array, S_THRESHOLD, None), scalar


def _restore_shape(value: np.ndarray, scalar: bool):
    value = np.asarray(value)
    if scalar:
        return value.reshape(()).item()
    return value


def _check_range(
    s: np.ndarray, max_energy: float, *, extrapolate: bool, tolerance: float = 1.0e-9
) -> None:
    if not extrapolate and np.any(s > max_energy**2 + tolerance):
        raise ValueError(
            f"This fit is supplied only up to sqrt(s)={max_energy:g} GeV. "
            "Pass extrapolate=True only if you deliberately want to use the "
            "phenomenological formula beyond its quoted range."
        )


def _sigma(s, mass=M_PI):
    return np.sqrt(1.0 - 4.0 * mass**2 / np.asarray(s, dtype=complex))


def _momentum(s):
    return np.sqrt(np.asarray(s, dtype=float) / 4.0 - M_PI**2)


def _energy_map(s):
    """Map sqrt(s) in [1.4, 2] GeV to x in [-1, 1]."""
    return 2.0 * (np.sqrt(s) - _E_MATCH) / (_E_MAP_MAX - _E_MATCH) - 1.0


def _energy_map_derivative_at_match():
    return 1.0 / ((_E_MAP_MAX - _E_MATCH) * _E_MATCH)


def _continuous_phase_from_s_matrix(s_matrix: np.ndarray) -> np.ndarray:
    return 0.5 * np.unwrap(np.angle(s_matrix))


# S0 wave below 1.4 GeV

def _jbar(s, mass):
    sigma = _sigma(s, mass)
    return (
        2.0 / np.pi
        + sigma / np.pi * np.log((sigma - 1.0) / (sigma + 1.0))
    )


def _s0_omega(s):
    root_s = np.sqrt(s)
    root_cut = np.sqrt(4.0 * M_K**2 - s)
    return (root_s - root_cut) / (root_s + root_cut)


def _s0_omega1(s):
    return 2.0 * (np.sqrt(s) - 2.0 * M_K) / (1.5 - 2.0 * M_K) - 1.0


def _s0_f(s, parameters: _S0Parameters):
    return M_K**2 * np.polynomial.chebyshev.chebval(
        _s0_omega1(s), parameters.K
    )


@lru_cache(maxsize=None)
def _s0_mass_and_coupling(
    fit: str = "I", *, parameters: _S0Parameters | None = None
) -> tuple[float, float]:
    """Return the erratum-corrected M^2 and G fixed by the f0 pole."""
    p = _S0_FITS[_fit_name(fit)] if parameters is None else parameters
    sp = p.sqrt_sp**2

    f_sp = _s0_f(sp, p)
    j_pi = _jbar(sp, M_PI)
    j_k = _jbar(sp, M_K)

    # Below-axis pole: the first-sheet zero requires sigma(s*) = -sigma(s)*.
    sigma_pi = -_sigma(sp, M_PI)

    f_r, f_i = f_sp.real, f_sp.imag
    jk_r, jk_i = j_k.real, j_k.imag
    jp_r, jp_i = j_pi.real, j_pi.imag
    sigma_r, sigma_i = sigma_pi.real, sigma_pi.imag
    s_r, s_i = sp.real, sp.imag

    denominator = (
        jp_i * s_r
        + jp_r * s_i
        + 2.0 * (sigma_i * s_i - s_r * sigma_r)
    )
    coupling = -(f_i * jk_r + f_r * jk_i + s_i) / denominator
    mass_squared = (
        (
            (f_i * jk_r + f_r * jk_i)
            * (
                s_i * (jp_i - 2.0 * sigma_r)
                - s_r * (jp_r + 2.0 * sigma_i)
            )
            + (jp_i - 2.0 * sigma_r) * (s_i**2 + s_r**2)
        )
        / denominator
        - (f_i * jk_i - f_r * jk_r)
    )
    return float(mass_squared), float(coupling)


def _s_matrix_00_low(s, fit: str = "I", *, parameters: _S0Parameters | None = None):
    p = _S0_FITS[_fit_name(fit)] if parameters is None else parameters
    z = np.asarray(s, dtype=complex) + _UPPER_RIM
    sigma_pi = _sigma(z, M_PI)

    omega = _s0_omega(z)
    conformal_series = np.polynomial.polynomial.polyval(omega, p.B)
    phi = (
        (1.0 / sigma_pi)
        * (M_PI**2 / (z - p.z0**2 / 2.0))
        * (p.z0**2 / (M_PI * np.sqrt(z)) + conformal_series)
    )
    s_conformal = (phi + 1j) / (phi - 1j)

    mass_squared, coupling = _s0_mass_and_coupling(fit, parameters=p)
    t_f0 = z * coupling / (
        mass_squared
        - z
        - _jbar(z, M_PI) * z * coupling
        - _jbar(z, M_K) * _s0_f(z, p)
    )
    s_f0 = 1.0 + 2j * sigma_pi * t_f0
    return s_conformal * s_f0


# P wave below 1.4 GeV

def _p_omega(s):
    p_alpha = 0.3
    p_s0 = 1.43**2
    root_s = np.sqrt(s)
    root_cut = np.sqrt(p_s0 - s)
    return (root_s - p_alpha * root_cut) / (
        root_s + p_alpha * root_cut
    )


def _jbar_pi_omega(s):
    delta = M_PI**2 - M_OMEGA**2
    mass_sum = M_PI**2 + M_OMEGA**2
    nu = np.sqrt(
        (s - (M_PI + M_OMEGA) ** 2)
        * (s - (M_PI - M_OMEGA) ** 2)
    )
    logarithms = np.log((nu - s + delta) / (nu + s + delta)) + np.log(
        (nu - s - delta) / (nu + s - delta)
    )
    return (
        1.0
        + (delta / s - mass_sum / delta) * np.log(M_OMEGA / M_PI)
        + nu / (2.0 * s) * logarithms
    ) / np.pi


def _s_matrix_11_low(s, fit: str = "I", *, parameters: _PParameters | None = None):
    p = _P_FITS[_fit_name(fit)] if parameters is None else parameters
    z = np.asarray(s, dtype=complex) + _UPPER_RIM
    sigma_pi = _sigma(z, M_PI)
    k_squared = z / 4.0 - M_PI**2

    conformal_series = np.polynomial.polynomial.polyval(_p_omega(z), p.B)
    phi = (
        (p.mhat_rho**2 - z)
        / (sigma_pi * k_squared)
        * (
            2.0 * M_PI**3 / (p.mhat_rho**2 * np.sqrt(z))
            + conformal_series
        )
    )
    s_conformal = (phi + 1j) / (phi - 1j)

    nu_squared = (
        (z - (M_PI + M_OMEGA) ** 2)
        * (z - (M_PI - M_OMEGA) ** 2)
    )
    k_pi_omega_squared = nu_squared / (4.0 * z)
    k_polynomial = np.polynomial.polynomial.polyval(
        z / S_PI_OMEGA - 1.0, p.K
    )
    delta_in = (
        _jbar_pi_omega(z)
        * k_squared ** 1.5
        * k_pi_omega_squared
        / (np.sqrt(z) * M_PI**2 * S_PI_OMEGA)
        * k_polynomial
    )
    return s_conformal * np.exp(2j * delta_in)


# Continuous low-energy phases and high-energy matching

def _s_matrix_low(s, wave, fit):
    if wave == "00":
        return _s_matrix_00_low(s, fit)
    if wave == "11":
        return _s_matrix_11_low(s, fit)
    raise ValueError("wave must be '00' or '11'.")


@lru_cache(maxsize=None)
def _low_interpolators(wave: str, fit: str):
    fit = _fit_name(fit)
    energy = np.linspace(2.0 * M_PI, _E_MATCH, _PHASE_GRID_SIZE)
    s_grid = energy**2

    s_values = _s_matrix_low(s_grid[1:], wave, fit)
    full_s_values = np.concatenate(([1.0 + 0.0j], s_values))
    phase = _continuous_phase_from_s_matrix(full_s_values)
    elasticity = np.abs(full_s_values)

    phase_interp = PchipInterpolator(s_grid, phase, extrapolate=False)
    eta_interp = PchipInterpolator(s_grid, elasticity, extrapolate=False)
    return phase_interp, eta_interp


@lru_cache(maxsize=None)
def _matching_data(wave: str, fit: str):
    phase_interp, eta_interp = _low_interpolators(wave, fit)
    phase_m = float(phase_interp(S_MATCH))
    phase_prime_m = float(phase_interp.derivative()(S_MATCH))
    eta_m = float(eta_interp(S_MATCH))
    eta_prime_m = float(eta_interp.derivative()(S_MATCH))
    return phase_m, phase_prime_m, eta_m, eta_prime_m


def _eta_low_exact(s, wave: str, fit: str):
    """Evaluate |S| directly, avoiding interpolation across a threshold cusp."""
    array = np.asarray(s, dtype=float)
    result = np.ones_like(array)
    above_threshold = array > S_THRESHOLD
    if np.any(above_threshold):
        s_values = _s_matrix_low(array[above_threshold], wave, fit)
        result[above_threshold] = np.abs(s_values)
    return result


def _phase_low_exact(s, wave: str, fit: str):
    """Evaluate arg(S)/2 exactly and use the grid only to select its branch."""
    array = np.asarray(s, dtype=float)
    result = np.zeros_like(array)
    above_threshold = array > S_THRESHOLD
    if np.any(above_threshold):
        selected_s = array[above_threshold]
        s_values = _s_matrix_low(selected_s, wave, fit)
        principal_phase = 0.5 * np.angle(s_values)
        reference_phase = _low_interpolators(wave, fit)[0](selected_s)
        branch_number = np.rint(
            (reference_phase - principal_phase) / np.pi
        )
        result[above_threshold] = principal_phase + np.pi * branch_number
    return result


def _phase_00_high(s, fit: str):
    p = _S0_FITS[_fit_name(fit)]
    phase_m, phase_prime_m, _, _ = _matching_data("00", fit)
    return _phase_00_high_parameters(s, p, phase_m, phase_prime_m)


def _phase_00_high_parameters(s, p, phase_m, phase_prime_m):
    """S0 high-energy formula with explicit low-energy matching data."""
    d0, d1, d2 = np.deg2rad(p.d_degrees)
    delta_coefficient = (
        phase_prime_m / _energy_map_derivative_at_match()
        + 4.0 * d0
        - 9.0 * d1
        + 16.0 * d2
    )
    x = _energy_map(s)
    return (
        phase_m
        + delta_coefficient * (np.polynomial.chebyshev.chebval(x, (0, 1)) + 1)
        + d0 * (np.polynomial.chebyshev.chebval(x, (0, 0, 1)) - 1)
        + d1 * (np.polynomial.chebyshev.chebval(x, (0, 0, 0, 1)) + 1)
        + d2 * (np.polynomial.chebyshev.chebval(x, (0, 0, 0, 0, 1)) - 1)
    )


def _phase_11_high(s, fit: str):
    p = _P_FITS[_fit_name(fit)]
    phase_m, phase_prime_m, _, _ = _matching_data("11", fit)
    return _phase_11_high_parameters(s, p, phase_m, phase_prime_m)


def _phase_11_high_parameters(s, p, phase_m, phase_prime_m):
    """P-wave high-energy formula with explicit low-energy matching data."""
    d_tail = np.deg2rad(p.d_degrees)

    d = np.zeros(7)
    d[2:] = d_tail
    d[1] = (
        phase_prime_m / _energy_map_derivative_at_match()
        + sum((-1.0) ** n * n**2 * d[n] for n in range(2, 7))
    )
    d[0] = phase_m - sum((-1.0) ** n * d[n] for n in range(1, 7))
    return np.polynomial.chebyshev.chebval(_energy_map(s), d)


def _eta_00_high(s, fit: str):
    p = _S0_FITS[_fit_name(fit)]
    _, _, eta_m, eta_prime_m = _matching_data("00", fit)
    eta_m = min(max(eta_m, np.finfo(float).tiny), 1.0)
    epsilon0 = np.sqrt(max(0.0, -np.log(eta_m)))
    if epsilon0 == 0.0:
        epsilon1 = 0.0
    else:
        q_m = np.sqrt(S_MATCH / 4.0 - M_PI**2)
        epsilon1 = -4.0 * q_m**2 * eta_prime_m / (epsilon0 * eta_m)

    epsilon2, epsilon3, epsilon4 = p.epsilon_high
    q = _momentum(s)
    q_m = np.sqrt(S_MATCH / 4.0 - M_PI**2)
    Q = q / q_m - 1.0
    exponent_root = (
        epsilon0
        + epsilon1 * Q
        + epsilon2 * Q**2
        + epsilon3 * Q**3
        + epsilon4 * Q**4
    )
    return np.exp(-(exponent_root**2))


def _eta_11_high(s, fit: str):
    p = _P_FITS[_fit_name(fit)]
    _, _, eta_m, eta_prime_m = _matching_data("11", fit)
    eta_m = min(max(eta_m, np.finfo(float).tiny), 1.0)
    root_at_match = np.sqrt(max(0.0, -np.log(eta_m)))
    x_prime_m = _energy_map_derivative_at_match()

    epsilon = np.zeros(5)
    epsilon[2:] = p.epsilon_high
    if root_at_match == 0.0:
        epsilon[1] = -sum(
            (-1.0) ** (n - 1) * n**2 * epsilon[n]
            for n in range(2, 5)
        )
    else:
        root_prime_x = -eta_prime_m / (
            2.0 * eta_m * root_at_match * x_prime_m
        )
        epsilon[1] = root_prime_x - sum(
            (-1.0) ** (n - 1) * n**2 * epsilon[n]
            for n in range(2, 5)
        )
    epsilon[0] = root_at_match - sum(
        (-1.0) ** n * epsilon[n] for n in range(1, 5)
    )

    exponent_root = np.polynomial.chebyshev.chebval(
        _energy_map(s), epsilon
    )
    return np.exp(-(exponent_root**2))


# Public interface

def _piecewise(s, wave, fit, extrapolate, low_function, high_function):
    """Apply the shared input checks and 1.4 GeV low/high split."""
    fit = _fit_name(fit)
    p = (_S0_FITS if wave == "00" else _P_FITS)[fit]
    array, scalar = _real_input(s)
    _check_range(array, p.max_energy, extrapolate=extrapolate)
    result = np.empty_like(array, dtype=float)
    low = array <= S_MATCH
    if np.any(low):
        result[low] = low_function(array[low], wave, fit)
    if np.any(~low):
        result[~low] = high_function(array[~low], fit)
    return _restore_shape(result, scalar)


def delta_pipi_00(s, fit: str = "I", *, extrapolate: bool = False):
    """Return the isoscalar S-wave phase delta_0^0(s), in radians."""
    return _piecewise(s, "00", fit, extrapolate, _phase_low_exact, _phase_00_high)


def delta_pipi_11(s, fit: str = "I", *, extrapolate: bool = False):
    """Return the isovector P-wave phase delta_1^1(s), in radians."""
    return _piecewise(s, "11", fit, extrapolate, _phase_low_exact, _phase_11_high)


def eta_pipi_00(s, fit: str = "I", *, extrapolate: bool = False):
    """Return the S0 elasticity eta_0^0(s)."""
    return _piecewise(s, "00", fit, extrapolate, _eta_low_exact, _eta_00_high)


def eta_pipi_11(s, fit: str = "I", *, extrapolate: bool = False):
    """Return the P-wave elasticity eta_1^1(s)."""
    return _piecewise(s, "11", fit, extrapolate, _eta_low_exact, _eta_11_high)


def S_pipi_00(s, fit: str = "I", *, extrapolate: bool = False):
    """Return S_0^0(s) = eta_0^0 exp(2 i delta_0^0)."""
    delta = delta_pipi_00(s, fit, extrapolate=extrapolate)
    eta = eta_pipi_00(s, fit, extrapolate=extrapolate)
    return eta * np.exp(2j * delta)


def S_pipi_11(s, fit: str = "I", *, extrapolate: bool = False):
    """Return S_1^1(s) = eta_1^1 exp(2 i delta_1^1)."""
    delta = delta_pipi_11(s, fit, extrapolate=extrapolate)
    eta = eta_pipi_11(s, fit, extrapolate=extrapolate)
    return eta * np.exp(2j * delta)


def _partial_wave(s, fit, extrapolate, s_matrix):
    """Convert S to t, retaining the threshold-zero convention."""
    array, scalar = _real_input(s)
    S_value = np.asarray(s_matrix(array, fit, extrapolate=extrapolate), dtype=complex)
    result = np.zeros_like(S_value)
    above = array > S_THRESHOLD
    result[above] = (S_value[above] - 1.0) / (
        2j * np.sqrt(1.0 - S_THRESHOLD / array[above])
    )
    return _restore_shape(result, scalar)


def t_pipi_00(s, fit: str = "I", *, extrapolate: bool = False):
    """Return t_0^0 from S=1+2 i sigma_pi t."""
    return _partial_wave(s, fit, extrapolate, S_pipi_00)


def t_pipi_11(s, fit: str = "I", *, extrapolate: bool = False):
    """Return t_1^1 from S=1+2 i sigma_pi t."""
    return _partial_wave(s, fit, extrapolate, S_pipi_11)


def get_phase_shift(wave: str, fit: str = "I") -> Callable:
    """Return an Omnes-ready phase callable for ``wave='S0'`` or ``'P'``."""
    normalized = str(wave).strip().upper().replace("_", "")
    if normalized in {"S", "S0", "00", "I0L0"}:
        return partial(delta_pipi_00, fit=fit)
    if normalized in {"P", "P1", "11", "I1L1"}:
        return partial(delta_pipi_11, fit=fit)
    raise ValueError("wave must identify the S0 (I=0,l=0) or P (I=1,l=1) wave.")


def kt_phase_shifts(fit: str = "I") -> dict[str, Callable]:
    """Return the phase functions used by the S0, P0 and Pperp KT waves."""
    s_wave = get_phase_shift("S0", fit)
    p_wave = get_phase_shift("P", fit)
    return {"S0": s_wave, "P0": p_wave, "Pperp": p_wave}


# Short aliases commonly used in notebooks.
delta00 = delta_pipi_00
delta11 = delta_pipi_11
eta00 = eta_pipi_00
eta11 = eta_pipi_11


__all__ = [
    "M_PI",
    "M_K",
    "M_OMEGA",
    "S_THRESHOLD",
    "S_KK",
    "S_PI_OMEGA",
    "S_MATCH",
    "delta_pipi_00",
    "delta_pipi_11",
    "eta_pipi_00",
    "eta_pipi_11",
    "S_pipi_00",
    "S_pipi_11",
    "t_pipi_00",
    "t_pipi_11",
    "get_phase_shift",
    "kt_phase_shifts",
    "delta00",
    "delta11",
    "eta00",
    "eta11",
]

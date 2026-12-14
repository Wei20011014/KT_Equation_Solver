"""Evaluate pi-pi phases for explicit parameters without changing global fits.

This module supplies the phase model needed by parameter-error propagation.
It reuses the central implementation's equations and branch prescription.
It does not specify a parameter covariance or assume a probability model.
"""

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from scipy.interpolate import PchipInterpolator

from dpipi.phases import pipi


S0Parameters = pipi._S0Parameters
PParameters = pipi._PParameters


@dataclass(frozen=True)
class ParameterizedPhase:
    """One S0 or P phase; arguments are s in GeV² and results are radians.

    ``parameters`` is an immutable parameter record; use ``dataclasses.replace``
    to vary a parameter. Each instance recomputes its own phase branch and
    high-energy value/slope matching, so variations propagate through both
    sides of the 1.4 GeV matching point. No module-level fit table is modified.

    ``matching_slope`` optionally fixes d(phase)/ds (rad/GeV²) for the
    high-energy branch only. This supports the original S0 uncertainty
    prescription, which freezes the matching slope at its central value.
    Varied curves then remain continuous, but need not have a continuous
    derivative at 1.4 GeV. ``matching_data`` always reports the actual
    low-energy value and slope, regardless of this override.
    """

    wave: str
    parameters: S0Parameters | PParameters
    matching_slope: float | None = field(default=None, kw_only=True)

    def __post_init__(self):
        normalized = str(self.wave).strip().upper()
        aliases = {"S0": "S0", "00": "S0", "P": "P", "P1": "P", "11": "P"}
        if normalized not in aliases:
            raise ValueError("wave must be 'S0' or 'P'.")
        object.__setattr__(self, "wave", aliases[normalized])
        p = self.parameters
        expected = S0Parameters if self.wave == "S0" else PParameters
        if not isinstance(p, expected):
            raise TypeError(f"{self.wave} requires {expected.__name__}.")
        lengths = (6, 4, 3) if self.wave == "S0" else (5, 4, 5)
        if tuple(map(len, (p.B, p.K, p.d_degrees))) != lengths:
            raise ValueError("Unexpected phase-parameter array lengths.")
        values = (*p.B, *p.K, *p.d_degrees, *p.epsilon_high, p.max_energy)
        if self.wave == "S0":
            values += (p.z0, p.sqrt_sp.real, p.sqrt_sp.imag)
            if not 0 < p.z0 < np.sqrt(2 * pipi.S_THRESHOLD):
                raise ValueError("The S0 Adler-zero parameter must stay below threshold.")
            if p.sqrt_sp.real <= 0 or p.sqrt_sp.imag >= 0:
                raise ValueError("The S0 pole parameter requires positive real and negative imaginary parts.")
        else:
            values += (p.mhat_rho,)
            if p.mhat_rho <= 2 * pipi.M_PI:
                raise ValueError("The rho mass parameter must lie above pi-pi threshold.")
        if not np.all(np.isfinite(values)) or p.max_energy < pipi._E_MATCH:
            raise ValueError("Phase parameters must be finite and cover the matching energy.")
        if self.matching_slope is not None and not np.isfinite(self.matching_slope):
            raise ValueError("The matching-slope override must be finite.")

    def _s_matrix_low(self, s):
        function = pipi._s_matrix_00_low if self.wave == "S0" else pipi._s_matrix_11_low
        return function(s, parameters=self.parameters)

    @cached_property
    def _branch_interpolator(self):
        energy = np.linspace(2 * pipi.M_PI, pipi._E_MATCH, pipi._PHASE_GRID_SIZE)
        grid = energy**2
        values = np.r_[1.0 + 0j, self._s_matrix_low(grid[1:])]
        if not np.all(np.isfinite(values)):
            raise ValueError("Parameters produce a non-finite low-energy S matrix.")
        phases = pipi._continuous_phase_from_s_matrix(values)
        return PchipInterpolator(grid, phases, extrapolate=False)

    @cached_property
    def matching_data(self):
        """Phase and d(phase)/ds at the 1.4 GeV matching point."""
        reference = self._branch_interpolator
        return (float(reference(pipi.S_MATCH)),
                float(reference.derivative()(pipi.S_MATCH)))

    @property
    def effective_matching_data(self):
        """Value and slope used above 1.4 GeV, including an optional slope override."""
        value, slope = self.matching_data
        return value, slope if self.matching_slope is None else float(self.matching_slope)

    def phase(self, s, *, extrapolate=False):
        array, scalar = pipi._real_input(s)
        pipi._check_range(array, self.parameters.max_energy, extrapolate=extrapolate)
        result = np.zeros_like(array)
        low = (array > pipi.S_THRESHOLD) & (array <= pipi.S_MATCH)
        if np.any(low):
            selected = array[low]
            principal = 0.5 * np.angle(self._s_matrix_low(selected))
            reference = self._branch_interpolator(selected)
            result[low] = principal + np.pi * np.rint((reference - principal) / np.pi)
        high = array > pipi.S_MATCH
        if np.any(high):
            function = (pipi._phase_00_high_parameters if self.wave == "S0"
                        else pipi._phase_11_high_parameters)
            result[high] = function(array[high], self.parameters, *self.effective_matching_data)
        if not np.all(np.isfinite(result)):
            raise ValueError("Parameters produce a non-finite phase.")
        return pipi._restore_shape(result, scalar)

    def __call__(self, s, *, extrapolate=False):
        return self.phase(s, extrapolate=extrapolate)


__all__ = ["S0Parameters", "PParameters", "ParameterizedPhase"]

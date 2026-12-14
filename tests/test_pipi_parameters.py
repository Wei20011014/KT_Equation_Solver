"""Explicit phase parameters preserve central fits and matching constraints."""

from dataclasses import replace
import unittest

import numpy as np

from dpipi.phases import pipi
from dpipi.phases.pipi_parameters import ParameterizedPhase


class ParameterizedPhaseTests(unittest.TestCase):
    def test_central_fits_match_existing_phases(self):
        s = np.unique(np.r_[np.linspace(pipi.S_THRESHOLD, 1.7**2, 1000),
                            pipi.S_THRESHOLD, pipi.S_KK, pipi.S_PI_OMEGA,
                            pipi.S_MATCH - 1.e-9, pipi.S_MATCH, pipi.S_MATCH + 1.e-9])
        for fit in ("I", "II", "III"):
            for wave, parameters, original in (
                ("S0", pipi._S0_FITS[fit], pipi.delta_pipi_00),
                ("P", pipi._P_FITS[fit], pipi.delta_pipi_11),
            ):
                with self.subTest(wave=wave, fit=fit):
                    model = ParameterizedPhase(wave, parameters)
                    np.testing.assert_allclose(model(s), original(s, fit), rtol=2.e-14, atol=2.e-14)
                    np.testing.assert_array_equal(model(s[::-1]), model(s)[::-1])
                    self.assertEqual(model(pipi.S_THRESHOLD), 0.)
                    self.assertIsInstance(model(0.5), float)

    def test_variations_recompute_matching_without_mutating_central_fit(self):
        step = 1.e-5
        points = pipi.S_MATCH + np.array([-step, 0., step])
        probe = np.array([0.6**2, 1.2**2, 1.6**2])
        for wave, central in (("S0", pipi._S0_FITS["I"]), ("P", pipi._P_FITS["I"])):
            with self.subTest(wave=wave):
                original = ParameterizedPhase(wave, central)
                expected = original(probe)
                changed = ParameterizedPhase(wave, replace(central, B=(central.B[0]+0.1, *central.B[1:])))
                self.assertGreater(abs(changed(1.6**2) - original(1.6**2)), 1.e-5)
                values = changed(points)
                np.testing.assert_allclose(values[1], changed.matching_data[0], atol=2.e-13)
                left, right = np.diff(values) / step
                self.assertLess(abs(left - right), 3.e-4)
                np.testing.assert_array_equal(original(probe), expected)
                self.assertIs(pipi._S0_FITS["I"] if wave == "S0" else pipi._P_FITS["I"], central)

    def test_physical_range_and_invalid_parameters(self):
        model = ParameterizedPhase("S0", pipi._S0_FITS["I"])
        for value in (np.nan, pipi.S_THRESHOLD - 0.01, 1.9**2):
            with self.assertRaises(ValueError):
                model(value)
        self.assertTrue(np.isfinite(model(1.9**2, extrapolate=True)))
        with self.assertRaises(ValueError):
            ParameterizedPhase("S0", replace(pipi._S0_FITS["I"], z0=float("nan")))

    def test_fixed_matching_slope_changes_only_high_energy_branch(self):
        central = ParameterizedPhase("S0", pipi._S0_FITS["I"])
        varied_parameters = replace(central.parameters, K=(5.14, *central.parameters.K[1:]))
        varied = ParameterizedPhase("S0", varied_parameters)
        fixed = ParameterizedPhase("S0", varied_parameters,
                                   matching_slope=central.matching_data[1])
        low_s = np.array([0.6**2, 1.2**2, pipi.S_MATCH])
        np.testing.assert_array_equal(fixed(low_s), varied(low_s))
        self.assertEqual(fixed.matching_data, varied.matching_data)
        self.assertEqual(fixed.effective_matching_data,
                         (varied.matching_data[0], central.matching_data[1]))
        self.assertGreater(abs(fixed(1.7**2) - varied(1.7**2)), 1.e-5)
        step = 1.e-7
        derivative_right = (fixed(pipi.S_MATCH + step) - fixed(pipi.S_MATCH)) / step
        self.assertAlmostEqual(derivative_right, central.matching_data[1], places=5)
        # A slope override leaves the value at the matching point continuous.
        self.assertLess(abs(fixed(pipi.S_MATCH + step) - fixed(pipi.S_MATCH)), 1.e-6)
        with self.assertRaises(ValueError):
            ParameterizedPhase("S0", central.parameters, matching_slope=float("nan"))


if __name__ == "__main__":
    unittest.main()

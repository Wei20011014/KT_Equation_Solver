"""Charge conventions and physical rate normalization."""

import unittest
import numpy as np

from dpipi import amplitude as amp, kinematics as kin, observables as obs


class PhysicsTests(unittest.TestCase):
    def setUp(self):
        self.s = np.array([0.15, 0.24])
        self.z = np.array([-0.4, 0.3])
        self.t = kin.t_of_s_z(self.s, self.z)
        self.u = kin.Sigma - self.s - self.t
        crossed = {
            iso: {"D0": 0.2, "D1": 0.03j, "Dtilde1": -0.1} for iso in ("1/2", "3/2")
        }
        self.solution = {
            "M": {"0": {"M0": 0.8, "M1": 0.3j, "Mtilde1": -0.1}},
            "N": crossed,
            "R": crossed,
        }

    def test_charge_coefficients_and_bose_parity(self):
        fixed = amp.all_fixed_isospin_form_factors(self.s, self.t, self.u, self.solution)
        swapped = amp.all_fixed_isospin_form_factors(self.s, self.u, self.t, self.solution)
        for iso in ("0", "1"):
            parity = (-1) ** int(iso)
            np.testing.assert_allclose(fixed[iso][0], parity * swapped[iso][0], atol=1e-12)
            np.testing.assert_allclose(fixed[iso][1], -parity * swapped[iso][1], atol=1e-12)
        f0, f1 = np.asarray(fixed["0"]), np.asarray(fixed["1"])
        expected = (
            f0 / np.sqrt(6) - f1 / 2,
            f0 / np.sqrt(6),
            f1 / np.sqrt(2),
            f0 / np.sqrt(6) + f1 / 2,
            f0 / np.sqrt(6),
            -f1 / np.sqrt(2),
        )
        for process, pair in zip(amp.PROCESS_ORDER, expected):
            actual = amp.physical_form_factors_from_fixed(fixed, process)
            np.testing.assert_allclose(actual, pair, atol=1e-12)

    def test_helicity_spin_average(self):
        h = amp.helicity_amplitudes_s(self.s, self.t, self.u, 1.2 - 0.4j, -0.3 + 0.2j)
        np.testing.assert_allclose(h["Hminus"], -h["Hplus"])
        np.testing.assert_allclose(h["Hperp"], np.sqrt(2) * h["Hplus"])
        expected = (
            abs(h["H0"]) ** 2 + abs(h["Hplus"]) ** 2 + abs(h["Hminus"]) ** 2
        ) / 3
        for representation in (h, {"H0": h["H0"], "Hperp": h["Hperp"]}):
            actual = obs.unpolarized_matrix_element_squared_from_helicity(representation)
            np.testing.assert_allclose(actual, expected)

    def test_dalitz_jacobian_and_identical_pions(self):
        process = "D10_to_D0_pip_pim"
        st = obs.differential_width_dsdt(self.s, self.t, self.solution, process)
        sz = obs.differential_width_dsdz(self.s, self.z, self.solution, process)
        jacobian = abs(kin.t_of_s_z(self.s, 1) - kin.t_of_s_z(self.s, -1)) / 2
        np.testing.assert_allclose(sz, st * jacobian)
        isoscalar = {"M": {"0": {"M0": 1}}}
        charged = obs.differential_width_dsdt(self.s, self.t, isoscalar, process)
        neutral = obs.differential_width_dsdt(
            self.s, self.t, isoscalar, "D10_to_D0_pi0_pi0"
        )
        np.testing.assert_allclose(neutral, charged / 2)

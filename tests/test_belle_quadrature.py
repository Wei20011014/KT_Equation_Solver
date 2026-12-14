"""Belle bin integrals checked without evaluating a KT amplitude."""

import unittest

import numpy as np
from scipy.integrate import quad

from dpipi import kinematics as kin
from dpipi.fitting import BinnedBasis
from dpipi.workflows.belle_fit import (
    DELTA_DSTAR,
    VETO_HALF_WIDTH,
    mass_quadrature,
)


def reference_s_limits(t):
    """Independent two-body construction in the D-pion rest frame."""
    parent2, daughter2, pion2 = kin.m_D1**2, kin.m_D**2, kin.m_pi**2

    def triangle(a, b, c):
        return a*a + b*b + c*c - 2*(a*b + a*c + b*c)

    middle = 2*pion2 + (parent2-pion2-t)*(t+pion2-daughter2)/(2*t)
    half_width = np.sqrt(
        max(0., triangle(parent2, t, pion2))
        * max(0., triangle(t, daughter2, pion2))
    )/(2*t)
    return middle-half_width, middle+half_width


def reference_bin_area(low, high, delta_dstar=DELTA_DSTAR):
    """Integrate in the opposite order: accepted t, then clipped s width."""
    threshold = (kin.m_D+kin.m_pi)**2
    endpoint = (kin.m_D1-kin.m_pi)**2
    veto_low, veto_high = (
        kin.m_D+delta_dstar+np.array([-1., 1.])*VETO_HALF_WIDTH
    )**2

    def accepted_s_width(t):
        s_low, s_high = reference_s_limits(t)
        return max(0., min(s_high, high**2)-max(s_low, low**2))

    area = 0.
    for lower, upper in ((threshold, veto_low), (veto_high, endpoint)):
        lower, upper = max(lower, threshold), min(upper, endpoint)
        if upper > lower:
            area += quad(accepted_s_width, lower, upper, epsabs=1.e-11,
                         epsrel=1.e-10, limit=300)[0]
    return area


def smooth_helicities(s, t):
    """Two interfering columns; no solver, Omnes input, or stored basis."""
    h0 = np.column_stack((np.ones_like(s), s+.2j*t))
    hperp = np.column_stack((.2*t, 1j*(s-.1*t)))
    return np.stack((h0, hperp), axis=1)


class BelleQuadratureTests(unittest.TestCase):
    def test_nodes_obey_physical_bins_and_only_t_is_vetoed(self):
        edges = np.linspace(.25, .55, 16)
        s, t, weights, bins = mass_quadrature(edges)
        u = kin.Sigma-s-t
        mass = np.sqrt(s)
        self.assertEqual(bins.dtype.kind, "i")
        self.assertTrue(np.all(np.isfinite(weights)))
        self.assertTrue(np.all(weights > 0))
        self.assertTrue(np.all(mass > 2*kin.m_pi))
        self.assertTrue(np.all(mass < kin.m_D1-kin.m_D))
        self.assertTrue(np.all((mass > edges[bins]) & (mass < edges[bins+1])))
        self.assertTrue(np.all(t > (kin.m_D+kin.m_pi)**2))
        self.assertTrue(np.all(u > (kin.m_D+kin.m_pi)**2))
        limits = np.array([reference_s_limits(value) for value in t])
        self.assertTrue(np.all((s > limits[:, 0]) & (s < limits[:, 1])))
        delta_t = np.abs(np.sqrt(t)-kin.m_D-DELTA_DSTAR)
        self.assertTrue(np.all(delta_t > VETO_HALF_WIDTH))
        # A mistaken symmetric t/u veto would remove these accepted nodes.
        delta_u = np.abs(np.sqrt(u)-kin.m_D-DELTA_DSTAR)
        self.assertTrue(np.any(delta_u < VETO_HALF_WIDTH))
        self.assertFalse(np.any(bins == 0))  # 0.25--0.27 is below threshold.
        self.assertTrue(np.any(bins == 1))   # The zero-count next bin is physical.

    def test_constant_phase_space_matches_independent_adaptive_integral(self):
        # Includes bins below, crossing, and above both kinematic endpoints.
        edges = np.array([.25, .27, .29, .35, .37, .45, .53, .55, .57, .60])
        # Also exercise a veto with allowed support on both sides of its band.
        for delta in (DELTA_DSTAR, .18):
            with self.subTest(delta_dstar=delta):
                s, t, weights, bins = mass_quadrature(
                    edges, mass_order=8, t_order=4, delta_dstar=delta
                )
                areas = np.bincount(bins, weights=weights, minlength=len(edges)-1)
                reference = np.array([
                    reference_bin_area(a, b, delta)
                    for a, b in zip(edges[:-1], edges[1:])
                ])
                np.testing.assert_allclose(areas, reference, rtol=2.e-8, atol=2.e-11)
                self.assertEqual(areas[0], 0.)
                self.assertEqual(areas[-1], 0.)
                self.assertGreater(areas[1], 0.)
                self.assertGreater(areas[-2], 0.)
                # H0=sqrt(3), Hperp=0 gives constant spin-averaged |M|^2=1.
                helicities = np.zeros((len(s), 2, 1), complex)
                helicities[:, 0, 0] = np.sqrt(3.)
                model = BinnedBasis.from_samples(
                    helicities, weights, bins, len(edges)-1
                )
                np.testing.assert_allclose(
                    model.matrices[:, 0, 0].real, reference,
                    rtol=2.e-8, atol=2.e-11,
                )

    def test_subbin_aggregation_preserves_interference_and_normalization(self):
        edges = np.linspace(.25, .55, 16)
        subbins = 5
        fine_edges = np.r_[
            np.concatenate([np.linspace(a, b, subbins+1)[:-1]
                            for a, b in zip(edges[:-1], edges[1:])]), edges[-1]
        ]

        def integrate(bin_edges):
            s, t, weights, bins = mass_quadrature(
                bin_edges, mass_order=10, t_order=8
            )
            return BinnedBasis.from_samples(
                smooth_helicities(s, t), weights, bins, len(bin_edges)-1
            )

        direct, fine = integrate(edges), integrate(fine_edges)
        summed = BinnedBasis(fine.matrices.reshape(15, subbins, 2, 2).sum(axis=1))
        np.testing.assert_allclose(summed.matrices, direct.matrices,
                                   rtol=2.e-8, atol=2.e-11)
        np.testing.assert_array_equal(summed.matrices[0], np.zeros((2, 2)))
        coefficients = np.array([1., -.4+.3j])
        probabilities = summed.probabilities(coefficients)
        np.testing.assert_allclose(
            probabilities, fine.probabilities(coefficients).reshape(15, subbins).sum(axis=1),
            rtol=2.e-14, atol=2.e-15,
        )
        self.assertAlmostEqual(probabilities.sum(), 1., places=14)
        self.assertEqual(probabilities[0], 0.)
        np.testing.assert_allclose(probabilities, summed.probabilities(3j*coefficients),
                                   rtol=2.e-14, atol=2.e-15)


if __name__ == "__main__":
    unittest.main()

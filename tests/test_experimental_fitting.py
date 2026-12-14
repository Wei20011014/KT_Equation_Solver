"""Poisson likelihood and curvature checks independent of a KT solver run."""

import unittest
import numpy as np

from dpipi.experimental_fitting import PoissonBasis, fit_poisson_basis, poisson_deviance


class ExperimentalFittingTests(unittest.TestCase):
    def setUp(self):
        self.h = np.array([[1., 0.], [0., 1.], [1., 1.], [1., -1.]])
        self.matrices = np.einsum("bi,bj->bij", self.h, self.h)
        self.background = np.array([2., 3., 1., 4.])
        self.counts = np.array([6, 4, 10, 5])

    def test_interfering_signal_with_background_is_recovered(self):
        model = PoissonBasis(self.matrices)
        result = fit_poisson_basis(model, self.counts, self.background, starts=10, seed=82)
        self.assertTrue(result["success"])
        self.assertAlmostEqual(result["signal_yield"], 15., places=6)
        np.testing.assert_allclose(result["coefficients"], [1., .5], atol=1.e-7)
        np.testing.assert_allclose(result["mu"], self.counts, atol=1.e-7)
        self.assertLess(abs(result["deviance"]), 1.e-10)
        self.assertEqual(len(result["start_results"]), 11)
        self.assertIsNotNone(result["diagnostics"]["parameter_covariance"])
        self.assertEqual(result["diagnostics"]["fisher_rank"], 2)
        self.assertGreater(result["raw_amplitude"][0], 0.)

    def test_exact_derivatives_include_background_and_empty_bins(self):
        model = PoissonBasis(self.matrices)
        a = np.array([1.3, -.7])
        counts = np.array([0, 3, 5, 1])
        background = np.array([0., .3, 0., 2.])
        loss, gradient, hessian = model.loss_gradient_hessian(a, counts, background)
        step = 1.e-5
        for j in range(2):
            shift = step*np.eye(2)[j]
            high = model.loss_gradient_hessian(a+shift, counts, background)
            low = model.loss_gradient_hessian(a-shift, counts, background)
            self.assertAlmostEqual(gradient[j], (high[0]-low[0])/(2*step), places=6)
            np.testing.assert_allclose(hessian[:, j], (high[1]-low[1])/(2*step), rtol=2.e-8, atol=2.e-8)
        covariance_jac = model.parameter_jacobian(a)
        def reported(v):
            raw = model.transform@v
            return np.r_[model.signal_and_jacobian(v)[0].sum(), raw[1:]/raw[0]]
        for j in range(2):
            shift = step*np.eye(2)[j]
            np.testing.assert_allclose(covariance_jac[:, j], (reported(a+shift)-reported(a-shift))/(2*step), rtol=1.e-8)

    def test_single_shape_poisson_yield_and_uncertainty(self):
        model = PoissonBasis(np.array([1., 2., 3.])[:, None, None])
        fit = fit_poisson_basis(model, [10, 20, 30], [0., 0., 0.], starts=3)
        self.assertAlmostEqual(fit["signal_yield"], 60., places=6)
        self.assertAlmostEqual(fit["diagnostics"]["parameter_covariance"][0, 0], 60., places=6)
        self.assertLess(abs(fit["deviance"]), 1.e-10)

    def test_zero_signal_boundary_and_poisson_zero_limits(self):
        self.assertEqual(poisson_deviance([0, 0], [0, 2]), 4.)
        self.assertTrue(np.isinf(poisson_deviance([1], [0])))
        fit = fit_poisson_basis(self.matrices, [0, 0, 0, 0], [0., 2., 1., 0.], starts=3)
        self.assertLess(fit["signal_yield"], 1.e-12)
        self.assertIsNone(fit["coefficients"])
        self.assertIsNone(fit["diagnostics"]["covariance_white"])
        self.assertTrue(np.isfinite(fit["pearson_chi2"]))

    def test_column_scaling_and_selection_do_not_change_fit(self):
        h = np.column_stack((self.h[:, 0]*1.e10, np.ones(4), self.h[:, 1]*1.e-10))
        matrices = np.einsum("bi,bj->bij", h, h)
        fit = fit_poisson_basis(matrices, self.counts, self.background, columns=[0, 2], starts=10, seed=82)
        np.testing.assert_allclose(fit["mu"], self.counts, atol=2.e-7)
        np.testing.assert_allclose(fit["coefficients"], [1., .5e20], rtol=1.e-7)
        np.testing.assert_array_equal(fit["columns"], [0, 2])

    def test_rank_deficiency_and_impossible_observations_are_explicit(self):
        h = np.column_stack((self.h[:, 0], self.h[:, 0]))
        with self.assertRaisesRegex(ValueError, "rank deficient"):
            PoissonBasis(np.einsum("bi,bj->bij", h, h))
        matrices = np.concatenate((self.matrices, np.zeros((1, 2, 2))))
        with self.assertRaisesRegex(ValueError, "zero model and background support"):
            fit_poisson_basis(matrices, [6, 4, 10, 5, 1], [2, 3, 1, 4, 0], starts=1)
        with self.assertRaisesRegex(ValueError, "integers"):
            fit_poisson_basis(self.matrices, [1.5, 4, 10, 5], self.background, starts=1)

    def test_local_fisher_does_not_invent_error_for_unmeasured_direction(self):
        matrices = np.array([np.eye(2), 2*np.eye(2)])
        fit = fit_poisson_basis(matrices, [10, 20], [0., 0.], starts=3)
        self.assertEqual(fit["diagnostics"]["fisher_rank"], 1)
        self.assertIsNone(fit["diagnostics"]["covariance_white"])
        self.assertIsNone(fit["diagnostics"]["parameter_covariance"])

    def test_reused_white_initial_and_shape_jacobian(self):
        model = PoissonBasis(self.matrices)
        first = fit_poisson_basis(model, self.counts, self.background, starts=4)
        second = fit_poisson_basis(model, self.counts, self.background, starts=1, initial=first)
        np.testing.assert_allclose(second["mu"], first["mu"], atol=1.e-7)
        a = first["white_amplitude"]
        p, jac = model.probabilities_and_jacobian(a)
        np.testing.assert_allclose(jac.sum(axis=0), 0., atol=1.e-14)
        for j in range(2):
            shift = np.eye(2)[j]*1.e-5
            numerical = (model.probabilities_and_jacobian(a+shift)[0]-model.probabilities_and_jacobian(a-shift)[0])/2.e-5
            np.testing.assert_allclose(jac[:, j], numerical, rtol=1.e-8, atol=1.e-10)


if __name__ == "__main__":
    unittest.main()

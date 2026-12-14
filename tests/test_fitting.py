"""Likelihood tests independent of the KT solver and its regulator limit."""

import unittest
import numpy as np
from dpipi.fitting import BinnedBasis


class FittingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(73)
        self.h = rng.normal(size=(240, 2, 4))+1j*rng.normal(size=(240, 2, 4))
        self.weights = rng.uniform(.2, 2, 240)
        self.bins = np.repeat(np.arange(60), 4)
        self.model = BinnedBasis.from_samples(self.h, self.weights, self.bins, 60)

    def test_cache_matches_direct_interfering_intensity(self):
        c = np.array([1., .4+.2j, -.3j, .8])
        rate = self.weights*np.sum(abs(self.h@c)**2, axis=1)/3
        direct = np.bincount(self.bins, weights=rate)
        np.testing.assert_allclose(self.model.probabilities(c), direct/direct.sum(), rtol=2.e-14)
        np.testing.assert_allclose(self.model.probabilities(c),
                                   self.model.probabilities(2*np.exp(.7j)*c), rtol=2.e-14)

    def test_shape_gradient_and_asimov_recovery(self):
        truth = np.array([1., .4, -.3, .7])
        p, jac = self.model.real_probabilities_and_jacobian(truth[1:])
        for i in range(3):
            shift = np.eye(3)[i]*1.e-5
            a = self.model.real_probabilities_and_jacobian(truth[1:]+shift)[0]
            b = self.model.real_probabilities_and_jacobian(truth[1:]-shift)[0]
            np.testing.assert_allclose(jac[:, i], (a-b)/2.e-5, rtol=2.e-8, atol=1.e-11)
        fit = self.model.fit_real_shape(100000*p, [.1, -.1, .2])
        np.testing.assert_allclose(fit["coefficients"], truth, atol=2.e-7)
        self.assertLess(fit["kl_divergence"], 1.e-14)
        eigenvalues = np.linalg.eigvalsh(self.model.fisher(truth, 100000))
        self.assertGreater(eigenvalues[0], 0)

    def test_exact_redundancy_has_zero_information(self):
        h = self.h.copy()
        h[:, :, 3] = h[:, :, 2]
        model = BinnedBasis.from_samples(h, self.weights, self.bins, 60)
        information = model.fisher([1, .4, -.3, .7], 10000)
        null = np.array([0., 1., -1.])
        self.assertLess(np.linalg.norm(information@null), 1.e-10)

    def test_balancing_preserves_probabilities(self):
        balanced, factors = self.model.balanced()
        c = np.array([1., .3, -.2, .8])
        np.testing.assert_allclose(balanced.probabilities(c), self.model.probabilities(factors*c))

    def test_dalitz_quadrature_area(self):
        from scipy.integrate import quad
        from dpipi import kinematics as kin
        from dpipi.workflows.toy_fit import dalitz_quadrature
        (s, t, weights, bins), se, te = dalitz_quadrature(order=12)
        area = quad(lambda q: np.diff(kin.s_limits_at_t(q))[0],
                    kin.t_threshold, kin.t_decay_max, epsabs=1.e-10)[0]
        self.assertLess(abs(weights.sum()/area-1), 2.e-6)
        self.assertTrue(np.all(weights > 0))
        self.assertTrue(np.all((s > se[0]) & (s < se[-1])))
        self.assertTrue(np.all((t > te[0]) & (t < te[-1])))
        self.assertEqual(bins.dtype.kind, "i")

    def test_saved_cache_fit_does_not_load_or_solve_kt(self):
        import contextlib
        import io
        import json
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        from dpipi.workflows.toy_fit import main
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"cache.npz"
            np.savez_compressed(path, matrices=self.model.matrices,
                                metadata=np.array(json.dumps({"ready_for_fitting": False})))
            with patch("dpipi.workflows.toy_fit.BasisResult.load", side_effect=AssertionError("KT must not be loaded")):
                with contextlib.redirect_stdout(io.StringIO()):
                    main(["--cache", str(path), "--output", str(Path(folder)/"fit"),
                          "--events", "10000", "--allow-regulated"])
            result = json.loads((Path(folder)/"fit/closure.json").read_text())
            self.assertLess(result["asimov"]["max_bin_probability_error"], 1.e-8)
            self.assertEqual(len(result["pseudo_experiments"]), 3)


if __name__ == "__main__":
    unittest.main()

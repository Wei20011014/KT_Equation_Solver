"""Independent numerical checks for analytic Cauchy kernels and KT basis geometry."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.integrate import quad

from dpipi import amplitude
from dpipi import kinematics as kin
from dpipi.basis import (AnalyticOmnes, BasisResult, BasisSystem, ConstantOmnes,
                      PARAMETERS, Settings, cauchy_weights)


class BasisTests(unittest.TestCase):
    def test_cauchy_linear_and_rims(self):
        knots = np.array([1., 1.3, 2., 3.])
        f = 2+3*knots
        for z in (0., 1.3, 1.8, 4., 1.8+.3j, 1.8-.3j):
            for side in (-1, 0, 1):
                if np.isreal(z):
                    log = np.log(abs((3-z)/(1-z)))+(1j*side*np.pi if 1 < z < 3 else 0)
                else:
                    log = np.log(3-z)-np.log(1-z)
                expected = 6+(2+3*z)*log
                self.assertLess(abs(cauchy_weights(knots, z, side)@f-expected), 2.e-13)

    def test_cauchy_against_adaptive_quadrature(self):
        knots = np.array([.7, 1., 1.8, 2., 3.])
        f = np.array([2+1j, -1j, 3-2j, -2+4j, 1j])
        for z in (.2, 1.4+.04j, 2.1-.2j):
            expected = 0j
            for a, b, fa, fb in zip(knots[:-1], knots[1:], f[:-1], f[1:]):
                integrand = lambda y: (fa+(fb-fa)*(y-a)/(b-a))/(y-z)
                expected += quad(lambda y: integrand(y).real, a, b, epsabs=1.e-11)[0]
                expected += 1j*quad(lambda y: integrand(y).imag, a, b, epsabs=1.e-11)[0]
            self.assertLess(abs(cauchy_weights(knots, z)@f-expected), 1.e-11)

    def test_omnes_normalization_phase_and_tail(self):
        x = np.linspace(1, 4, 50)
        delta = np.linspace(0, np.pi, 50)
        omega = AnalyticOmnes(x, delta, np.pi)
        self.assertLess(abs(omega(0)-1), 1.e-14)
        for y in (1.1, 1.7, 2.5, 3.8, 4.5):
            value = omega(y)
            self.assertLess(abs(value/abs(value)-np.exp(1j*omega.phase(y))), 1.e-12)
            self.assertLess(abs(omega.evaluate_boundary(y, -1)-value.conjugate()), 1.e-12)
        self.assertLess(abs(omega(-2.e5)/omega(-1.e5)-.5), 2.e-5)
        pole = ConstantOmnes(4, 1)
        self.assertLess(abs(pole(-2.e5)/pole(-1.e5)-.5), 2.e-5)

    def test_very_narrow_phase_ramp_far_from_the_cut(self):
        # The zero-width limit is an exactly known normalized pole. This
        # detects cancellation in primitive differences on tiny intervals.
        center, halfwidth = 4., 5.e-9
        om = AnalyticOmnes([center-halfwidth, center+halfwidth, 6.], [0., np.pi, np.pi], np.pi)
        z = np.array([.2, 3.5+.1j, 5.-.2j, -100.])
        np.testing.assert_allclose(om(z), 1/(1-z/center), rtol=2.e-11, atol=2.e-12)

    def test_cubic_cauchy_against_independent_spline_quadrature(self):
        from scipy.interpolate import CubicSpline
        from dpipi.dispersion import cubic_cauchy_weights
        knots = np.array([.7, 1., 1.3, 1.8, 2., 3.])
        f = np.array([2+1j, -1j, 3-2j, -2+4j, 1j, 2.])
        spline = CubicSpline(knots, f, bc_type="natural")
        for z in (.2, 1.3, 1.4, 4., 1.4+.04j, 2.1-.2j, -100.):
            interior = np.isreal(z) and knots[0] < z < knots[-1]
            def integrand(y):
                if interior:
                    return spline(z, 1) if abs(y-z) < 1.e-10 else (spline(y)-spline(z))/(y-z)
                return spline(y)/(y-z)
            expected = 0j
            for a, b in zip(knots[:-1], knots[1:]):
                expected += quad(lambda y: integrand(y).real, a, b, epsabs=2.e-11)[0]
                expected += 1j*quad(lambda y: integrand(y).imag, a, b, epsabs=2.e-11)[0]
            if interior:
                expected += spline(z)*(np.log(abs((knots[-1]-z)/(knots[0]-z)))+1j*np.pi)
            actual = cubic_cauchy_weights(knots, z)@f
            self.assertLess(abs(actual-expected), 2.e-9)
        linear = 2+3*knots
        z = np.array([.2, 1.3, 1.8+.01j, 4.])
        np.testing.assert_allclose(cubic_cauchy_weights(knots, z)@linear,
                                   cauchy_weights(knots, z)@linear, rtol=2.e-12, atol=2.e-12)

    def test_contour_orientation_and_direct_projections(self):
        settings = Settings(grid_size=8, angular_points=20, phase_points=40)
        system = BasisSystem(settings, [ConstantOmnes(1, 0)]*9)
        for target, q in (("s", .2), ("s", .6), ("t", 4.8), ("t", 5.3), ("u", 5.3)):
            for source in (v for v in ("s", "t", "u") if v != target):
                x, z, w, K = system.geometry(target, source, q)
                self.assertLess(abs(sum(w)-2), 2.e-12)
                self.assertLess(abs(sum(w*z)), 2.e-12)
                self.assertLess(abs(sum(w*z*z)-2/3), 2.e-10)
            # Test normalization on the direct-channel polynomial blocks.
            z, w = np.polynomial.legendre.leggauss(30)
            if target == "s":
                K = system.recoil(q, kin.m_D)*np.sqrt(1-4*kin.m_pi**2/q)
                fa, fb = K*z/system.mass2, np.zeros_like(z)
                projected = system._project(target, q, z, w, K, fa, fb)
                self.assertLess(abs(projected[1]-1), 1.e-12)
                projected = system._project(target, q, z, w, K, np.zeros_like(z), np.ones_like(z))
                self.assertLess(abs(projected[1]), 1.e-10)
                self.assertLess(abs(projected[2]-1), 1.e-12)
            else:
                K = system.recoil(q, kin.m_pi)*np.sqrt(kin.kallen(q, kin.m_D**2, kin.m_pi**2))/q
                s = (system.sigma-q-system.delta_product/q+K*z)/2
                t = np.full_like(s, q) if target == "t" else system.sigma-q-s
                u = system.sigma-s-t
                for index, (_, fa, fb) in enumerate(system._source_factors(target, s, t, u, 0)):
                    projected = system._project(target, q, z, w, K, fa, fb)
                    self.assertLess(np.max(abs(projected-np.eye(3)[index])), 1.e-10)

    def test_zero_phase_limit_and_archive(self):
        settings = Settings(grid_size=8, angular_points=12, phase_points=40)
        system = BasisSystem(settings, [ConstantOmnes(kin.t_threshold, 0)]*9)
        result = system.solve()
        self.assertLess(np.max(abs(system.kernel)), 1.e-15)
        for i, grid in enumerate(system.grids):
            expected = np.zeros((len(grid), len(PARAMETERS)))
            for alpha, (wave, power) in enumerate(PARAMETERS):
                if i == wave:
                    expected[:, alpha] = (grid/kin.m_D1**2)**power
            self.assertLess(np.max(abs(result.state[i]-expected)), 1.e-12)
        self.assertLess(result.diagnostics["bose_relative_error"], 1.e-12)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"basis.npz"
            result.save(path)
            restored = BasisResult.load(path)
            self.assertLess(np.max(abs(result.evaluate(1, [.2, .5+.2j])
                                      -restored.evaluate(1, [.2, .5+.2j]))), 1.e-12)
        with self.assertRaises(ValueError):
            result.combine(np.ones(len(PARAMETERS)))
        combined = result.combine(np.ones(len(PARAMETERS)), allow_regulated=True)
        self.assertIs(combined["interpolators"]["N"], combined["interpolators"]["R"])
        self.assertLess(abs(combined["interpolators"]["M"]["0"]["M0"](.2)
                           -result.evaluate(0, .2, np.ones(len(PARAMETERS)))), 1.e-12)

    def test_legacy_archive_retains_original_sampling_defaults(self):
        import json
        settings = Settings(grid_size=8, angular_points=12, phase_points=80,
                            contour_refinement=False, resonance_refinement=False,
                            density_interpolation="linear")
        result = BasisSystem(settings).solve()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"old.npz"
            result.save(path)
            with np.load(path, allow_pickle=False) as data:
                arrays = {k: data[k].copy() for k in data.files}
            metadata = json.loads(str(arrays["metadata"]))
            for key in ("contour_refinement", "resonance_refinement", "density_interpolation"):
                metadata["settings"].pop(key)
            arrays["metadata"] = np.array(json.dumps(metadata))
            np.savez_compressed(path, **arrays)
            restored = BasisResult.load(path)
            self.assertFalse(restored.system.settings.contour_refinement)
            self.assertFalse(restored.system.settings.resonance_refinement)
            np.testing.assert_array_equal(restored.system.grids[0], result.system.grids[0])
            np.testing.assert_allclose(restored.evaluate(4, [4.03, 4.5+.02j]),
                                       result.evaluate(4, [4.03, 4.5+.02j]), rtol=2.e-14)

    def test_threshold_pole_contour_independence(self):
        settings = Settings(grid_size=8, angular_points=8, phase_points=40)
        omega = [ConstantOmnes(kin.t_threshold, 0) for _ in range(9)]
        omega[4] = omega[5] = ConstantOmnes(kin.t_threshold, 1)
        a = BasisSystem(settings, omega)
        b = BasisSystem(replace(settings, contour_clearance=.13), omega)
        for target, q in (("s", .165), ("s", .3), ("s", .6), ("t", 5.19), ("t", 5.3)):
            left, right = a.angular_rows(target, q), b.angular_rows(target, q)
            self.assertLess(np.max(abs(left-right))/max(1, np.max(abs(left))), 2.e-10)

    def test_refined_contour_preserves_moments_and_pole_integrals(self):
        omega = [ConstantOmnes(kin.t_threshold, 0) for _ in range(9)]
        omega[4] = omega[5] = ConstantOmnes(kin.t_threshold, 1)
        config = Settings(grid_size=8, angular_points=12, phase_points=40, contour_refinement=False)
        original = BasisSystem(config, omega)
        refined = BasisSystem(replace(config, contour_refinement=True), omega)
        for target, q in (("s", .12), ("s", .2), ("s", .6), ("t", 4.04), ("t", 5.3)):
            for source in (v for v in ("s", "t", "u") if v != target):
                _, z, w, _ = refined.geometry(target, source, q)
                for degree in range(4):
                    expected = 0 if degree % 2 else 2/(degree+1)
                    self.assertLess(abs(np.sum(w*z**degree)-expected), 1.e-8)
            a, b = original.angular_rows(target, q), refined.angular_rows(target, q)
            # The old long V loses digits near the Dpi threshold; use it
            # only as a 1e-7 reference in this cancellation-sensitive case.
            self.assertLess(np.max(abs(a-b))/max(1, np.max(abs(b))), 1.e-7)

    def test_narrow_resonance_contour_refinement(self):
        from dpipi.phases.dpi_pwave import DStarPWave
        from dpipi.phases.omnes_inputs import _dstar_phase_table
        model = DStarPWave(m_d=kin.m_D, m_pi=kin.m_pi)
        om = AnalyticOmnes(*_dstar_phase_table(model, 2.4, 3.5, 300))
        omega = [ConstantOmnes(kin.t_threshold, 0) for _ in range(9)]
        omega[4] = omega[5] = om
        config = Settings(grid_size=8, angular_points=24, phase_points=40,
                          contour_refinement=True)
        a = BasisSystem(config, omega)
        b = BasisSystem(replace(config, angular_points=32, contour_clearance=.08), omega)
        for target, q in (("s", .12), ("s", .2), ("t", 4.027)):
            left, right = a.angular_rows(target, q), b.angular_rows(target, q)
            self.assertLess(np.max(abs(left-right))/max(1, np.max(abs(right))), 1.e-6)

    def test_nonzero_phase_discontinuity(self):
        system = BasisSystem(Settings(grid_size=8, angular_points=12, phase_points=80))
        result = system.solve()
        for i, grid in enumerate(system.grids):
            upper = result.evaluate(i, grid, side=1)
            lower = result.evaluate(i, grid, side=-1)
            hats = result.hats[system.offsets[i]:system.offsets[i+1]]
            phase = system.omega[i].phase(grid)
            expected = 2j*(upper+hats)*(np.exp(-1j*phase)*np.sin(phase))[:, None]
            error = np.max(abs(upper-lower-expected))/max(1, np.max(abs(expected)))
            self.assertLess(error, 2.e-11)


class FormFactorBasisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = BasisSystem(Settings(grid_size=8, angular_points=12,
                                          phase_points=80)).solve()

    def test_reconstruct_then_combine_matches_combine_then_reconstruct(self):
        s = np.array([.12, .22])[:, None]
        z = np.array([-.7, .1, .8])[None, :]
        K = np.sqrt(kin.kallen(s, kin.m_D1**2, kin.m_D**2))*np.sqrt(1-4*kin.m_pi**2/s)
        t = (kin.Sigma-s-K*z)/2
        rng = np.random.default_rng(612)
        coefficients = rng.normal(size=len(PARAMETERS))+1j*rng.normal(size=len(PARAMETERS))
        solution = self.result.combine(coefficients, allow_regulated=True)
        expected = amplitude.all_fixed_isospin_form_factors(s, t, None, solution)
        basis = self.result.isospin_form_factor_basis(s, t, real_mass=True, chunk_size=2)
        for iso in ("0", "1"):
            for column, value in zip(basis[iso], expected[iso]):
                self.assertEqual(column.shape, (2, 3, len(PARAMETERS)))
                np.testing.assert_allclose(column@coefficients, value, rtol=2.e-11, atol=2.e-11)
        for process in amplitude.PROCESS_ORDER:
            columns = self.result.physical_form_factor_basis(s, t, process=process, real_mass=True)
            expected_pair = amplitude.physical_form_factors(s, t, None, solution, process)
            for column, value in zip(columns, expected_pair):
                np.testing.assert_allclose(column@coefficients, value, rtol=2.e-11, atol=2.e-11)

    def test_regulated_bose_parities_column_by_column(self):
        s, t = .19, 4.4
        u = self.result.system.sigma-s-t
        forward = self.result.isospin_form_factor_basis(s, t, u)
        reverse = self.result.isospin_form_factor_basis(s, u, t)
        for iso in ("0", "1"):
            parity = (-1)**int(iso)
            self.assertEqual(forward[iso][0].shape, (len(PARAMETERS),))
            np.testing.assert_allclose(forward[iso][0], parity*reverse[iso][0], atol=2.e-12)
            np.testing.assert_allclose(forward[iso][1], -parity*reverse[iso][1], atol=2.e-12)

    def test_reject_mixed_mass_conventions(self):
        with self.assertRaisesRegex(ValueError, "s.t.u"):
            self.result.isospin_form_factor_basis(.2, 4.4, kin.Sigma-.2-4.4)
        with self.assertRaises(ValueError):
            self.result.isospin_form_factor_basis(.2, np.nan)
        with self.assertRaises(ValueError):
            self.result.isospin_form_factor_basis(.2, 4.4, chunk_size=0)
        with self.assertRaises(ValueError):
            self.result.physical_form_factor_basis(.2, 4.4, process="invalid")


if __name__ == "__main__":
    unittest.main()

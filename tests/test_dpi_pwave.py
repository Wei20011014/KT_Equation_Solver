"""Notebook reproduction and narrow-resonance phase/Omnes checks."""

import ast
import json
from pathlib import Path
import unittest

import numpy as np

from dpipi import kinematics as kin
from dpipi.basis import Settings
from dpipi.dispersion import AnalyticOmnes, ConstantOmnes
from dpipi.phases.dpi_pwave import DStarPWave
from dpipi.phases.omnes_inputs import _dstar_phase_table, build_omnes


class DStarPWaveTests(unittest.TestCase):
    def test_matches_supplied_notebook_amplitude(self):
        notebook = Path(__file__).resolve().parents[1]/"notebooks/DPi_Pwave.ipynb"
        cells = json.loads(notebook.read_text())["cells"]
        namespace = {}
        for cell in cells[:2]:
            source = ast.parse("".join(cell["source"]))
            # The reference calculation needs no plotting import or output.
            source.body = [node for node in source.body if not
                           (isinstance(node, ast.Import) and any(
                               alias.name.startswith("matplotlib") for alias in node.names))]
            exec(compile(source, str(notebook), "exec"), namespace)
        for model in (DStarPWave(), DStarPWave(m_d=kin.m_D, m_pi=kin.m_pi)):
            namespace.update(mD=model.m_d, mpi=model.m_pi)
            center = model.resonance["phase_half_pi_t_GeV2"]
            points = np.r_[model.threshold+1.e-6, center-1.e-5, center, center+1.e-5,
                           2.013**2, 2.1**2, 2.4**2]
            reference = np.array([namespace["dstaramp"](t) for t in points])
            np.testing.assert_allclose(model.amplitude(points), reference, rtol=2.e-9)

    def test_phase_branch_and_threshold(self):
        model = DStarPWave(m_d=kin.m_D, m_pi=kin.m_pi)
        center = model.resonance["phase_half_pi_t_GeV2"]
        width = model.resonance["denominator_half_width_t_GeV2"]
        points = center+width*np.array([-10., -1., 0., 1., 10.])
        phases = model.phase(points)
        self.assertEqual(model.phase(model.threshold), 0.)
        self.assertEqual(model.phase(model.threshold-.1), 0.)
        self.assertTrue(np.all(np.diff(phases) > 0))
        self.assertAlmostEqual(model.phase(center), np.pi/2, places=8)
        amp = model.amplitude(points)
        np.testing.assert_allclose(np.exp(1j*phases), -amp/abs(amp), atol=1.e-13)
        np.testing.assert_array_equal(model.phase(points[::-1]), phases[::-1])

    def test_resolved_omnes_and_grid_refinement(self):
        model = DStarPWave(m_d=kin.m_D, m_pi=kin.m_pi)
        center = model.resonance["phase_half_pi_t_GeV2"]
        width = model.resonance["denominator_half_width_t_GeV2"]
        points = center+width*np.linspace(-10, 10, 81)
        coarse = AnalyticOmnes(*_dstar_phase_table(model, 2.4, 3.5, 250))
        fine = AnalyticOmnes(*_dstar_phase_table(model, 2.4, 3.5, 500))
        self.assertLess(np.max(abs(coarse(points)/fine(points)-1)), .005)
        self.assertLess(abs(fine(0)-1), 1.e-13)
        self.assertGreater(fine(center).imag, 100)
        self.assertLess(abs(fine(model.threshold+1.e-8)), 1.e4)
        np.testing.assert_allclose(fine(points)/abs(fine(points)),
                                   np.exp(1j*fine.phase(points)), atol=2.e-11)
        self.assertLess(np.max(abs(fine.phase(points)-model.phase(points))), .001)

    def test_factory_uses_resonance_for_both_half_isospin_helicities(self):
        waves, provenance = build_omnes(Settings(phase_points=80))
        self.assertIsInstance(waves[4], AnalyticOmnes)
        self.assertIs(waves[4], waves[5])
        self.assertEqual(waves[4].x[0], kin.t_threshold)
        for index in (7, 8):
            self.assertIsInstance(waves[index], ConstantOmnes)
            self.assertEqual(waves[index].index, 0)
        self.assertIn("DPi_Pwave.ipynb", provenance["dpi_P_half"])


if __name__ == "__main__":
    unittest.main()

"""Portable package paths, bundled Belle inputs, and relocated basis caches."""

import argparse
from contextlib import redirect_stdout
import hashlib
import io
import os
from pathlib import Path
import runpy
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from dpipi import paths
from dpipi.workflows import belle_continuous, belle_fit, belle_fit_checks


class PackagePathTests(unittest.TestCase):
    def evaluate_paths(self, *, checkout=False, override=None):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            package = root / "installation" / "dpipi"
            package.mkdir(parents=True)
            script = package / "paths.py"
            shutil.copyfile(paths.__file__, script)
            if checkout:
                (package.parent / "pyproject.toml").write_text("[project]\nname = 'dpipi-kt'\n")
            working = root / "working"
            working.mkdir()
            environment = dict(os.environ)
            environment.pop("DPIPI_OUTPUT_DIR", None)
            if override is not None:
                environment["DPIPI_OUTPUT_DIR"] = override
            with patch.dict(os.environ, environment, clear=True), patch("pathlib.Path.cwd", return_value=working):
                result = runpy.run_path(str(script))
            return result, package, working

    def test_checkout_outputs_stay_with_source(self):
        result, package, _ = self.evaluate_paths(checkout=True)
        self.assertEqual(result["OUTPUT_DIR"], package.parent / "output")
        self.assertEqual(result["DATA_DIR"], package / "data")

    def test_installed_outputs_use_working_directory(self):
        result, package, working = self.evaluate_paths()
        self.assertEqual(result["OUTPUT_DIR"], working / "output")
        self.assertEqual(result["DATA_DIR"], package / "data")

    def test_environment_override_applies_to_both_installation_modes(self):
        target = Path(tempfile.gettempdir()).resolve() / "kt-output-override"
        for checkout in (False, True):
            with self.subTest(checkout=checkout):
                result, _, _ = self.evaluate_paths(checkout=checkout, override=str(target))
                self.assertEqual(result["OUTPUT_DIR"], target)

    def test_environment_override_expands_home(self):
        result, _, _ = self.evaluate_paths(override="~/kt-output-override")
        self.assertEqual(result["OUTPUT_DIR"], Path.home() / "kt-output-override")


class BellePathTests(unittest.TestCase):
    def test_default_input_is_bundled_and_usable(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "cache"
            matrices = np.zeros((15, 12, 12), complex)
            with patch.object(belle_fit, "make_mass_cache", return_value=(matrices, {})) as make_cache:
                with redirect_stdout(io.StringIO()):
                    belle_fit.main(["--output", str(output), "--allow-regulated", "--subbins", "1"])
            self.assertEqual(make_cache.call_args.args[0],
                             paths.OUTPUT_DIR / "kt_basis_dstar/stable_256/basis.npz")
            with np.load(output / "mass_cache.npz", allow_pickle=False) as cache:
                self.assertEqual(cache["counts"].sum(), 169)
                self.assertEqual(cache["counts"].shape, (15,))
                self.assertAlmostEqual(cache["background"].sum(), 56.3663)
                np.testing.assert_allclose(cache["edges"], np.linspace(.25, .55, 16))

    def test_belle_command_defaults_follow_output_directory(self):
        class ParsedArguments(Exception):
            pass

        parse_args = argparse.ArgumentParser.parse_args

        def capture(parser, argv):
            raise ParsedArguments(parse_args(parser, argv))

        output = Path(tempfile.gettempdir()).resolve() / "kt-command-outputs"
        cases = (
            (belle_fit, ["--output", str(output)],
             {"basis": output / "kt_basis_dstar/stable_256/basis.npz",
              "data": paths.DATA_DIR / "belle_2005_fig2/fig2_left_m_pipi.csv"}),
            (belle_fit_checks, [], {"folder": output / "belle_2005_fit"}),
            (belle_continuous, [],
             {"fit_folder": output / "belle_2005_fit/preliminary",
              "pdf_output": output / "pdf/kt_fit_12_parameters.pdf"}),
        )
        for module, argv, expected in cases:
            with self.subTest(command=module.__name__):
                with patch.object(module, "OUTPUT_DIR", output), patch.object(argparse.ArgumentParser, "parse_args", capture):
                    with self.assertRaises(ParsedArguments) as caught:
                        module.main(argv)
                args = caught.exception.args[0]
                for name, value in expected.items():
                    self.assertEqual(getattr(args, name), value)

    def test_relocated_basis_retains_hash_check(self):
        with tempfile.TemporaryDirectory() as folder:
            basis_path = Path(folder) / "relocated.npz"
            content = b"basis contents for path validation"
            basis_path.write_bytes(content)
            metadata = {"basis": str(Path(folder) / "missing-original.npz"),
                        "basis_sha256": hashlib.sha256(content).hexdigest()}
            with patch.object(belle_continuous.BasisResult, "load") as load:
                self.assertIs(belle_continuous.load_fitted_basis(metadata, basis_path), load.return_value)
                load.assert_called_once_with(basis_path)
                load.reset_mock()
                basis_path.write_bytes(b"different basis")
                with self.assertRaisesRegex(ValueError, "differs from the fitted basis"):
                    belle_continuous.load_fitted_basis(metadata, basis_path)
                load.assert_not_called()


if __name__ == "__main__":
    unittest.main()

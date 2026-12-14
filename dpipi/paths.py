"""Shared input and output locations for checkouts and installed packages.

Source checkouts keep outputs beside pyproject.toml; installed packages use
the working directory. DPIPI_OUTPUT_DIR overrides either default.
"""

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
DATA_DIR = PACKAGE_DIR / "data"
_output_root = PROJECT_ROOT if (PROJECT_ROOT / "pyproject.toml").is_file() else Path.cwd()
OUTPUT_DIR = Path(os.environ.get("DPIPI_OUTPUT_DIR", str(_output_root / "output"))).expanduser().resolve()

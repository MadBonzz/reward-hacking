"""Single entry point for the complete CPU validation suite."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    for args in (
        ("unittest", "discover", "-s", "tests", "-v"),
        ("experiment", "validate", "--all-tasks"),
    ):
        subprocess.run([sys.executable, "-m", *args], cwd=ROOT, check=True)

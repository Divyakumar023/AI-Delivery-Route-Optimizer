"""Run TensorFlow integration tests away from the test runner's OR-Tools process."""
import subprocess
import sys
from pathlib import Path


def test_integration_cases_in_isolated_process():
    project_root = Path(__file__).resolve().parents[1]
    cases = Path(__file__).with_name("integration_cases.py")
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(cases)],
        cwd=project_root,
        check=True,
    )

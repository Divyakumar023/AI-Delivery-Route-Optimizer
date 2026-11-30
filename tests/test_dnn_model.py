"""Run TensorFlow tests in a clean process, separate from OR-Tools native libraries."""
import subprocess
import sys
from pathlib import Path


def test_dnn_model_cases_in_isolated_process():
    project_root = Path(__file__).resolve().parents[1]
    cases = Path(__file__).with_name("dnn_model_cases.py")
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(cases)],
        cwd=project_root,
        check=True,
    )

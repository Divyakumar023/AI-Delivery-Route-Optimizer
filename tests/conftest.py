"""Shared fixtures. SYNTHETIC data lives ONLY here, for software unit tests - never for project results."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import config  # noqa: E402
from src.route_utils import CostMatrix, RoutingInstance, haversine_matrix  # noqa: E402


def make_line_instance(n_customers=6, demand=5, capacity=100, with_tw=False):
    """Depot at lng 0, customers along a line east of it (0.01 degree apart)."""
    lat = np.zeros(n_customers + 1)
    lng = np.arange(n_customers + 1) * 0.01
    d = np.array([0] + [demand] * n_customers, dtype=np.int64)
    svc = np.array([0.0] + [60.0] * n_customers)
    tw = [None] * (n_customers + 1) if with_tw else None
    return RoutingInstance("TEST", [f"s{i}" for i in range(n_customers + 1)], lat, lng, d, capacity, svc, tw,
                           types=["Station"] + ["Dropoff"] * n_customers)


def seconds_matrix(inst, speed_mps=10.0):
    m = haversine_matrix(inst).matrix / speed_mps
    return CostMatrix(np.rint(m).astype(np.int64), "seconds", "dnn")


@pytest.fixture
def line_inst():
    return make_line_instance()


@pytest.fixture
def isolated_config(tmp_path, monkeypatch):
    """Redirect every config path into tmp_path so tests never touch real project outputs."""
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    monkeypatch.setattr(config, "PREPARED_DIR", prepared)
    monkeypatch.setattr(config, "EXTRA_SEARCH_DIRS", [])
    monkeypatch.setenv("PREPARED_DIR", str(prepared))
    models = tmp_path / "models"
    outputs = tmp_path / "outputs"
    res = outputs / "results"
    models.mkdir()
    res.mkdir(parents=True)
    monkeypatch.setattr(config, "MODELS_DIR", models)
    monkeypatch.setattr(config, "OUTPUTS_DIR", outputs)
    monkeypatch.setattr(config, "RESULTS_DIR", res)
    monkeypatch.setattr(config, "FIGURES_DIR", outputs / "figures")
    monkeypatch.setattr(config, "LOGS_DIR", outputs / "logs")
    monkeypatch.setattr(config, "CACHE_DIR", outputs / "cache")
    monkeypatch.setenv("MODELS_DIR", str(models))
    monkeypatch.setenv("OUTPUTS_DIR", str(outputs))
    monkeypatch.setattr(config, "HISTORY_PATH", res / "h.json")
    monkeypatch.setattr(config, "METRICS_PATH", res / "m.json")
    monkeypatch.setattr(config, "PREDICTIONS_PATH", res / "p.csv")
    monkeypatch.setattr(config, "TRAIN_CONFIG_PATH", res / "c.json")
    monkeypatch.setattr(config, "COMPARISON_LOG", res / "runs.csv")
    monkeypatch.setattr(config, "MODEL_PATH", models / "travel_time_dnn.keras")
    return prepared

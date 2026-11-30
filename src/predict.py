"""Prediction: single origin->destination and full directed matrices for one routing scenario.

Feature contract (names the builder can produce; the prepared files choose which are used):
  origin_lat, origin_lng, dest_lat, dest_lng, distance_km (alias haversine_km / geo_distance_km),
  departure_hour, executor_capacity_cm3, origin_n_packages, dest_n_packages,
  origin_stop_volume_cm3, dest_stop_volume_cm3, origin_service_time_s, dest_service_time_s,
  origin_type_<Type>, dest_type_<Type>.
If the metadata asks for a column outside this list, a clear error names it (adjust _base_features).
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import config
from src import data_loader as dl
from src import evaluate_model
from src.route_utils import CostMatrix, RoutingInstance
from src.utils import haversine_m


class FeatureError(ValueError):
    pass


class DNNInferenceError(RuntimeError):
    pass


def _base_features(inst: RoutingInstance, I: np.ndarray, J: np.ndarray, departure_hour: Optional[float],
                   capacity: Optional[float]) -> Dict[str, np.ndarray]:
    f = {
        "origin_lat": inst.lat[I], "origin_lng": inst.lng[I], "dest_lat": inst.lat[J], "dest_lng": inst.lng[J],
    }
    # Names emitted by the bundled preprocessing script use "destination";
    # retain the shorter historical aliases too.
    f["destination_lat"], f["destination_lng"] = f["dest_lat"], f["dest_lng"]
    d = haversine_m(inst.lat[I], inst.lng[I], inst.lat[J], inst.lng[J]) / 1000.0
    for a in ("distance_km", "haversine_km", "geo_distance_km"):
        f[a] = d
    n = len(I)
    if departure_hour is not None:
        f["departure_hour"] = np.full(n, departure_hour)
    if capacity is not None:
        f["executor_capacity_cm3"] = np.full(n, float(capacity))
        f["vehicle_capacity_cm3"] = f["executor_capacity_cm3"]
    if inst.n_packages is not None:
        f["origin_n_packages"], f["dest_n_packages"] = inst.n_packages[I], inst.n_packages[J]
        f["origin_package_count"], f["destination_package_count"] = f["origin_n_packages"], f["dest_n_packages"]
    if inst.demand is not None:
        f["origin_stop_volume_cm3"], f["dest_stop_volume_cm3"] = inst.demand[I], inst.demand[J]
        f["destination_volume_cm3"] = f["dest_stop_volume_cm3"]
    if inst.service_s is not None:
        f["origin_service_time_s"], f["dest_service_time_s"] = inst.service_s[I], inst.service_s[J]
        f["destination_service_time_seconds"] = f["dest_service_time_s"]
    return f


def build_pair_features(inst: RoutingInstance, I: np.ndarray, J: np.ndarray, feature_columns: List[str],
                        meta: dict) -> np.ndarray:
    base = _base_features(inst, I, J, inst.departure_hour, inst.capacity)
    cols, missing = [], []
    for c in feature_columns:
        if c in base:
            cols.append(np.asarray(base[c], dtype=np.float64))
        elif c.startswith(("origin_type_", "dest_type_", "destination_type_")) and inst.types is not None:
            side, t = ("origin", I) if c.startswith("origin_type_") else ("dest", J)
            typ = c.split("_type_", 1)[1]
            cols.append((np.asarray(inst.types)[t] == typ).astype(np.float64))
        else:
            missing.append(c)
    if missing:
        raise FeatureError(f"Cannot build model feature(s) {missing} from the selected route. "
                           f"Ensure the prepared stop/route files provide them (see predict.py docstring).")
    X = np.column_stack(cols)
    mean, scale = meta.get("feature_mean") or {}, meta.get("feature_scale") or {}
    for k, c in enumerate(feature_columns):     # apply the TRAINING scaler stored in the metadata
        if c in mean and c in scale and float(scale[c]) != 0:
            X[:, k] = (X[:, k] - float(mean[c])) / float(scale[c])
    return X.astype(np.float32)


class TravelTimePredictor:
    def __init__(self, model_path=None):
        self.meta = dl.load_scaling_metadata()
        self.features = self.meta["feature_columns"]
        if not self.features:
            raise FeatureError("dnn_scaling_metadata.json lists no feature_columns.")
        self.model_path = Path(model_path or config.MODEL_PATH)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {self.model_path}. Train it first: python -m src.train_model")

    def _to_seconds(self, y_scaled) -> np.ndarray:
        return np.maximum(0.0, evaluate_model.inverse_target(y_scaled, self.meta))

    def _predict_scaled(self, X: np.ndarray) -> np.ndarray:
        """Run TensorFlow in a child process to isolate its native protobuf from OR-Tools."""
        with tempfile.TemporaryDirectory(prefix="dnn-inference-") as tmp:
            input_path = Path(tmp) / "features.npy"
            output_path = Path(tmp) / "predictions.npy"
            np.save(input_path, X, allow_pickle=False)
            env = os.environ.copy()
            env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
            try:
                subprocess.run(
                    [sys.executable, "-m", "src.dnn_inference_worker",
                     "--model", str(self.model_path),
                     "--input", str(input_path),
                     "--output", str(output_path)],
                    cwd=config.PROJECT_ROOT,
                    env=env,
                    check=True,
                    capture_output=True,
                    text=True,
                )
            except subprocess.CalledProcessError as exc:
                details = (exc.stderr or exc.stdout or "").strip()
                if details:
                    details = details[-2000:]
                raise DNNInferenceError(
                    f"TensorFlow inference worker exited with code {exc.returncode}"
                    + (f": {details}" if details else ".")) from exc
            if not output_path.exists():
                raise DNNInferenceError("TensorFlow inference worker did not produce predictions.")
            predictions = np.load(output_path, allow_pickle=False)
        if predictions.ndim != 1 or len(predictions) != len(X):
            raise DNNInferenceError(
                f"TensorFlow inference returned shape {predictions.shape}; expected ({len(X)},).")
        return predictions

    def predict_pair(self, inst: RoutingInstance, i: int, j: int) -> float:
        if not (0 <= i < inst.n and 0 <= j < inst.n):
            raise IndexError("origin/destination index out of range")
        X = build_pair_features(inst, np.array([i]), np.array([j]), self.features, self.meta)
        return float(self._to_seconds(self._predict_scaled(X))[0])

    def predict_matrix(self, inst: RoutingInstance, batch_size: int = 8192) -> CostMatrix:
        """Directed matrix: M[i][j] = predicted seconds i->j. Only this scenario's n^2 pairs."""
        n = inst.n
        I, J = np.where(~np.eye(n, dtype=bool))
        X = np.empty((len(I), len(self.features)), dtype=np.float32)
        for s in range(0, len(I), batch_size):
            sl = slice(s, s + batch_size)
            X[sl] = build_pair_features(inst, I[sl], J[sl], self.features, self.meta)
        out = self._to_seconds(self._predict_scaled(X)) if len(X) else np.empty(0)
        M = np.zeros((n, n), dtype=np.int64)
        M[I, J] = np.rint(out).astype(np.int64)
        return CostMatrix(M, "seconds", "dnn")

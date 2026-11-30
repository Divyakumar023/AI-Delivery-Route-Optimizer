import json
import numpy as np
import pandas as pd
import pytest
import config
from src import data_loader as dl, dnn_model, evaluate_model, train_model
from src.predict import TravelTimePredictor, FeatureError
from tests.conftest import make_line_instance

FEATS = ["origin_lat", "origin_lng", "dest_lat", "dest_lng", "distance_km"]


def _synthetic_prepared(folder, n=600, seed=0):
    """Synthetic data for SOFTWARE tests only (target = noisy function of distance)."""
    rng = np.random.default_rng(seed)
    meta = {"feature_columns": FEATS, "target_column": "travel_time_value",
            "scaler": {"mean": {f: 0.0 for f in FEATS}, "scale": {f: 1.0 for f in FEATS}},
            "target_mean": 600.0, "target_std": 300.0}
    (folder / "dnn_scaling_metadata.json").write_text(json.dumps(meta))
    for name, k in (("train", n), ("validation", n // 4), ("test", n // 4)):
        X = rng.normal(size=(k, 5))
        y = 0.8 * np.abs(X[:, 4]) + 0.05 * rng.normal(size=k)
        df = pd.DataFrame(X, columns=FEATS); df["travel_time_value"] = y
        df.to_csv(folder / f"dnn_{name}_ready.csv" if name != "validation" else folder / "dnn_validation_ready.csv", index=False)


def test_architecture_matches_milestone():
    m = dnn_model.build_model(5)
    kinds = [type(l).__name__ for l in m.layers]
    assert kinds == ["Dense", "BatchNormalization", "ReLU", "Dropout", "Dense", "BatchNormalization", "ReLU",
                     "Dropout", "Dense", "Dense"]
    assert [l.units for l in m.layers if type(l).__name__ == "Dense"] == [128, 64, 32, 1]
    assert [l.rate for l in m.layers if type(l).__name__ == "Dropout"] == [0.2, 0.2]
    assert m.output_shape == (None, 1)


def test_metrics_known_values():
    r = evaluate_model.regression_metrics([1, 2, 3], [1, 2, 3])
    assert r["MAE"] == 0 and r["R2"] == 1
    r = evaluate_model.regression_metrics([0, 0], [3, 4])
    assert r["MAE"] == 3.5 and r["MSE"] == 12.5 and abs(r["RMSE"] - 12.5 ** 0.5) < 1e-12
    with pytest.raises(ValueError):
        evaluate_model.regression_metrics([], [])


def test_train_save_load_predict_roundtrip(isolated_config):
    _synthetic_prepared(isolated_config)
    res = train_model.train(epochs=3, batch_size=64, model_path=config.MODEL_PATH)
    assert config.MODEL_PATH.exists() and config.HISTORY_PATH.exists()
    assert "seconds" in res["metrics"] and res["metrics"]["seconds"]["n_samples"] == 150
    assert config.PREDICTIONS_PATH.exists()
    assert len(json.loads(config.HISTORY_PATH.read_text())["val_loss"]) >= 1
    p = TravelTimePredictor(config.MODEL_PATH)
    inst = make_line_instance(4)
    cm = p.predict_matrix(inst)
    assert cm.matrix.shape == (5, 5) and (np.diag(cm.matrix) == 0).all() and (cm.matrix >= 0).all()
    assert cm.source == "dnn" and cm.unit == "seconds"
    assert p.predict_pair(inst, 0, 3) == pytest.approx(cm.matrix[0, 3], abs=1)
    with pytest.raises(IndexError):
        p.predict_pair(inst, 0, 99)


def test_same_seed_is_reproducible(isolated_config):
    _synthetic_prepared(isolated_config)
    a = train_model.train(epochs=2, batch_size=64, seed=7, model_path=config.MODEL_PATH, evaluate_test=False)
    b = train_model.train(epochs=2, batch_size=64, seed=7, model_path=config.MODEL_PATH, evaluate_test=False)
    assert a["config"]["best_val_loss"] == pytest.approx(b["config"]["best_val_loss"], rel=1e-3)


def test_missing_model_and_files_give_clear_errors(isolated_config):
    with pytest.raises(FileNotFoundError):
        dnn_model.load_model(config.MODEL_PATH)
    with pytest.raises(FileNotFoundError):
        train_model.train(epochs=1, model_path=config.MODEL_PATH)


def test_unknown_feature_in_metadata_is_reported():
    from src.predict import build_pair_features
    inst = make_line_instance(3)
    with pytest.raises(FeatureError):
        build_pair_features(inst, np.array([0]), np.array([1]), ["mystery_feature"], {})


def test_unscaled_target_error_when_stats_missing():
    with pytest.raises(ValueError):
        evaluate_model.inverse_target([0.1], {"target_scaled": True})


def test_metrics_agree_with_scikit_learn():
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    rng = np.random.default_rng(1)
    y, p = rng.normal(size=200), rng.normal(size=200)
    r = evaluate_model.regression_metrics(y, p)
    assert r["MAE"] == pytest.approx(mean_absolute_error(y, p))
    assert r["MSE"] == pytest.approx(mean_squared_error(y, p))
    assert r["R2"] == pytest.approx(r2_score(y, p))

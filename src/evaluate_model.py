"""Regression metrics and evaluation of the saved DNN on the TEST split."""
import json
from typing import Dict, Optional

import numpy as np

import config


def regression_metrics(y_true, y_pred) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and of equal length")
    err = y_pred - y_true
    mse = float(np.mean(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1.0 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else float("nan")
    return {"MAE": float(np.mean(np.abs(err))), "MSE": mse, "RMSE": float(np.sqrt(mse)), "R2": r2,
            "n_samples": int(y_true.size)}


def inverse_target(y_scaled, meta: dict):
    """Scaled target -> seconds. Raises if the metadata cannot support it."""
    if not meta.get("target_scaled"):
        return np.asarray(y_scaled, dtype=np.float64)
    if meta.get("target_mean") is None or meta.get("target_scale") is None:
        raise ValueError("Target is scaled but dnn_scaling_metadata.json has no target mean/std; "
                         "cannot convert predictions to seconds (see data_loader.parse_scaling_metadata).")
    return np.asarray(y_scaled, dtype=np.float64) * float(meta["target_scale"]) + float(meta["target_mean"])


def evaluate_model_on_test(model, meta: Optional[dict] = None, save: bool = True) -> Dict:
    """Evaluate on the held-out TEST file (only call after training is finished)."""
    from src import data_loader as dl
    meta = meta or dl.load_scaling_metadata()
    X, y, feats = dl.load_dnn_split("test", meta)
    pred_s = model.predict(X, batch_size=4096, verbose=0).ravel()
    out = {"scaled_units": regression_metrics(y, pred_s)}
    try:
        ya, pa = inverse_target(y, meta), inverse_target(pred_s, meta)
        out["seconds"] = regression_metrics(ya, pa)
        import pandas as pd
        df = pd.DataFrame({"actual_s": ya, "predicted_s": pa})
        df["abs_error_s"] = (df.predicted_s - df.actual_s).abs()
        if save:
            config.ensure_dirs()
            df.to_csv(config.PREDICTIONS_PATH, index=False)
    except ValueError as e:
        out["seconds"] = None
        out["note"] = str(e)
    if save:
        config.ensure_dirs()
        config.METRICS_PATH.write_text(json.dumps(out, indent=2))
    return out


def load_saved_metrics() -> Optional[Dict]:
    return json.loads(config.METRICS_PATH.read_text()) if config.METRICS_PATH.exists() else None


def load_saved_history() -> Optional[Dict]:
    return json.loads(config.HISTORY_PATH.read_text()) if config.HISTORY_PATH.exists() else None


if __name__ == "__main__":
    from src import dnn_model
    print(json.dumps(evaluate_model_on_test(dnn_model.load_model()), indent=2))

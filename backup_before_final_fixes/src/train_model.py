"""Train the DNN on the prepared TRAIN file; select by VALIDATION loss; test only at the end.
Run:  python -m src.train_model [--epochs 100] [--batch-size 512]"""
import argparse
import json
import time

import numpy as np

import config
from src import data_loader as dl
from src import dnn_model, evaluate_model
from src.utils import setup_logging

log = setup_logging("train")


def train(epochs: int = config.MAX_EPOCHS, batch_size: int = config.BATCH_SIZE,
          lr: float = config.LEARNING_RATE, seed: int = config.RANDOM_SEED,
          model_path=None, meta: dict = None, evaluate_test: bool = True) -> dict:
    keras = dnn_model._keras()
    model_path = model_path or config.MODEL_PATH   # resolved at call time
    config.ensure_dirs()
    meta = meta or dl.load_scaling_metadata()
    Xtr, ytr, feats = dl.load_dnn_split("train", meta)
    Xva, yva, _ = dl.load_dnn_split("val", meta)
    log.info("train %s, val %s, %d features", Xtr.shape, Xva.shape, len(feats))
    np.random.seed(seed)
    model = dnn_model.build_model(Xtr.shape[1], lr, seed=seed)
    cbs = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=config.EARLY_STOP_PATIENCE,
                                      restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(str(model_path), monitor="val_loss", save_best_only=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6),
    ]
    t0 = time.perf_counter()
    hist = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=epochs, batch_size=batch_size,
                     callbacks=cbs, verbose=2, shuffle=True)
    secs = time.perf_counter() - t0
    history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    config.HISTORY_PATH.write_text(json.dumps(history, indent=2))
    cfg = {"seed": seed, "epochs_run": len(history["loss"]), "max_epochs": epochs, "batch_size": batch_size,
           "learning_rate": lr, "n_train": int(len(Xtr)), "n_val": int(len(Xva)), "features": feats,
           "train_seconds": secs, "best_val_loss": float(min(history["val_loss"]))}
    config.TRAIN_CONFIG_PATH.write_text(json.dumps(cfg, indent=2))
    result = {"config": cfg}
    if evaluate_test:     # test data touched ONLY here, after training/model selection finished
        best = dnn_model.load_model(model_path)
        result["metrics"] = evaluate_model.evaluate_model_on_test(best, meta)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=config.MAX_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    a = ap.parse_args()
    try:
        print(json.dumps(train(a.epochs, a.batch_size, a.lr), indent=2))
    except FileNotFoundError as e:
        raise SystemExit(f"\nCannot train: {e}")

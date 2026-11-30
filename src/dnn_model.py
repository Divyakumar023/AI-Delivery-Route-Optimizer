"""DNN for travel-time regression - architecture from the Milestone 2 document:
Input -> Dense128 -> BatchNorm -> ReLU -> Dropout0.2 -> Dense64 -> BatchNorm -> ReLU -> Dropout0.2
      -> Dense32 -> ReLU -> Dense1.   Adam optimizer, MSE loss."""
import os

import config

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


class DNNUnavailable(RuntimeError):
    pass


def _keras():
    try:
        import keras
        return keras
    except Exception as e:
        raise DNNUnavailable(
            "TensorFlow/Keras could not be imported. Install it with `pip install tensorflow` "
            "(Apple Silicon Macs: Python 3.11 + the standard `tensorflow` wheel; no separate "
            "tensorflow-macos is needed for recent versions).") from e


def build_model(input_dim: int, learning_rate: float = config.LEARNING_RATE,
                dropout: float = 0.2, seed: int = config.RANDOM_SEED):
    keras = _keras()
    layers = keras.layers
    keras.utils.set_random_seed(seed)                       # reproducibility
    model = keras.Sequential([
        keras.Input(shape=(input_dim,)),
        layers.Dense(128), layers.BatchNormalization(), layers.ReLU(), layers.Dropout(dropout),
        layers.Dense(64), layers.BatchNormalization(), layers.ReLU(), layers.Dropout(dropout),
        layers.Dense(32, activation="relu"),
        layers.Dense(1),
    ], name="travel_time_dnn")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss="mse",
                  metrics=[keras.metrics.MeanAbsoluteError(name="mae")])
    return model


def save_model(model, path=None):
    path = str(path or config.MODEL_PATH)       # resolved at call time
    os.makedirs(os.path.dirname(path), exist_ok=True)
    model.save(path)
    return path


def load_model(path=None):
    keras = _keras()
    path = path or config.MODEL_PATH            # resolved at call time
    if not os.path.exists(str(path)):
        raise FileNotFoundError(f"Trained model not found at {path}. Train it first: python -m src.train_model")
    return keras.models.load_model(str(path))

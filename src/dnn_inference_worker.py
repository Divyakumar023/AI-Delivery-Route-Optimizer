"""TensorFlow-only subprocess entry point for DNN inference."""
import argparse
from pathlib import Path

import numpy as np

from src import dnn_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    features = np.load(args.input, allow_pickle=False)
    if features.ndim != 2:
        raise ValueError(f"Expected a 2D feature array; got shape {features.shape}.")
    model = dnn_model.load_model(args.model)
    if features.shape[1] != model.input_shape[-1]:
        raise ValueError(
            f"Feature width {features.shape[1]} does not match model input width {model.input_shape[-1]}.")
    predictions = model.predict(features, batch_size=4096, verbose=0).reshape(-1)
    np.save(args.output, predictions, allow_pickle=False)


if __name__ == "__main__":
    main()

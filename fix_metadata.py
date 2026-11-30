
import json
import shutil
import numpy as np
import pandas as pd
from pathlib import Path

base = Path("data/processed")

print("Checking dataset...")

train = pd.read_csv(
    base / "dnn_train.csv",
    usecols=["travel_time_value", "travel_time_scaled"]
)

mean = float(train["travel_time_value"].mean())
std = float(train["travel_time_value"].std(ddof=0))

print("Training mean:", mean)
print("Training std:", std)

if not np.isfinite(std) or std == 0:
    raise ValueError("Invalid standard deviation")

# Verify all three splits.
for split in ["train", "val", "test"]:
    df = pd.read_csv(
        base / f"dnn_{split}.csv",
        usecols=["travel_time_value", "travel_time_scaled"]
    )

    expected = (df["travel_time_value"] - mean) / std
    error = np.max(
        np.abs(expected - df["travel_time_scaled"])
    )

    print(split, "scaling error:", error)

    if error > 1e-4:
        raise ValueError(
            f"{split} scaling mismatch. Metadata not changed."
        )

# Identify model features.
columns = list(
    pd.read_csv(base / "dnn_train.csv", nrows=0).columns
)

features = [
    c for c in columns
    if c.startswith("numeric__")
    or c.startswith("categorical__")
]

if len(features) != 15:
    raise ValueError(f"Expected 15 features, found {len(features)}")

# Create correct metadata.
metadata = {
    "feature_columns": features,
    "target_column": "travel_time_scaled",
    "target_scaling": {
        "method": "standard",
        "mean": mean,
        "std": std
    },
    "features_already_scaled": True,
    "target_original_column": "travel_time_value",
    "target_unit": "seconds",
    "excluded_model_columns": ["route_id", "split"],
    "split_method": "Existing route-level train/validation/test split"
}

path = base / "dnn_scaling_metadata.json"

# Backup existing metadata.
if path.exists():
    shutil.copy2(path, str(path) + ".backup")

with open(path, "w") as f:
    json.dump(metadata, f, indent=4)

print("\nSUCCESS!")
print("Features:", len(features))
print("Target:", metadata["target_column"])
print("Metadata updated:", path)

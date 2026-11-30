"""Central configuration. Every path/default lives here; no other module hardcodes paths.

Override any folder without editing code by setting an environment variable, e.g.
    export PREPARED_DIR=/Users/me/project/cleaned_data
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# DNN inference runs in an isolated TensorFlow worker; set to 0 to disable it.
ENABLE_DNN_IN_STREAMLIT = os.environ.get("ENABLE_DNN_IN_STREAMLIT", "1") == "1"


def _env_path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, str(default))).expanduser()


# ---------------------------------------------------------------- input data
# Folder holding the PREPARED files (dnn_*_ready.csv, routes_preprocessed.csv, ...).
# The submitted project stores these files beside the application in ../cleaned_data.
# Keep data/processed as the fallback for a conventional deployment layout.
_BUNDLED_PREPARED_DIR = PROJECT_ROOT.parent / "cleaned_data"
PREPARED_DIR = _env_path(
    "PREPARED_DIR",
    _BUNDLED_PREPARED_DIR if _BUNDLED_PREPARED_DIR.exists() else PROJECT_ROOT / "data" / "processed",
)
# Extra places searched (one level) when a file is not directly in PREPARED_DIR.
EXTRA_SEARCH_DIRS = [
    PREPARED_DIR / "cleaned_data",
    PREPARED_DIR / "amazon_last_mile_preprocessing",   # layout from the stage-2 zip
    PROJECT_ROOT / "data" / "raw",
    PROJECT_ROOT / "cleaned_data",
]

# Logical name -> candidate file names, in priority order (first one found is used).
FILE_CANDIDATES = {
    "dnn_train": ["dnn_train_ready.csv"],
    "dnn_val": ["dnn_validation_ready.csv"],
    "dnn_test": ["dnn_test_ready.csv"],
    "scaling_meta": ["dnn_scaling_metadata.json"],
    "routes": ["routes_preprocessed.csv", "cleaned_dataset.csv"],
    "stops": ["ortools_stops_prepared.csv", "stops_with_features.csv", "cleaned_stops.csv.gz"],
    "stops_sequence": ["stops_with_sequence.csv"],
    "time_windows": ["stop_time_windows.csv"],
    "travel_times": ["travel_times_pairs.csv"],
    "split_ids": ["split_route_ids.csv"],
}

# ---------------------------------------------------------------- outputs
MODELS_DIR = _env_path("MODELS_DIR", PROJECT_ROOT / "models")
OUTPUTS_DIR = _env_path("OUTPUTS_DIR", PROJECT_ROOT / "outputs")
RESULTS_DIR = OUTPUTS_DIR / "results"
FIGURES_DIR = OUTPUTS_DIR / "figures"
LOGS_DIR = OUTPUTS_DIR / "logs"
CACHE_DIR = OUTPUTS_DIR / "cache"

MODEL_PATH = MODELS_DIR / "travel_time_dnn.keras"
HISTORY_PATH = RESULTS_DIR / "training_history.json"
METRICS_PATH = RESULTS_DIR / "dnn_test_metrics.json"
PREDICTIONS_PATH = RESULTS_DIR / "dnn_test_predictions.csv"
TRAIN_CONFIG_PATH = RESULTS_DIR / "dnn_training_config.json"
COMPARISON_LOG = RESULTS_DIR / "comparison_runs.csv"

# ---------------------------------------------------------------- DNN training
RANDOM_SEED = 42
TARGET_COLUMN = "travel_time_value"
BATCH_SIZE = 512
MAX_EPOCHS = 100
LEARNING_RATE = 1e-3
EARLY_STOP_PATIENCE = 10
# Columns that must NEVER be model inputs (leakage / identifiers). Guarded in train_model.
FORBIDDEN_FEATURES = {
    "route_id", "origin_stop_id", "dest_stop_id", "stop_id", "actual_position",
    "stop_sequence", "sequence", "route_score", "route_score_encoded", "invalid_sequence_score",
    "n_attempted", "n_rejected", "travel_time_value",
}

# ---------------------------------------------------------------- travel_times_pairs.csv columns
# Candidate header names; the first present is used (see data_loader.load_actual_matrix).
TT_COLUMN_CANDIDATES = {
    "route": ["route_id", "RouteID"],
   "origin": [
    "origin_stop_id", "origin_stop", "from_stop_id",
    "from_stop", "origin", "stop_a"
],
"dest": [
    "dest_stop_id", "destination_stop_id", "destination_stop",
    "to_stop_id", "to_stop", "dest", "stop_b"
],
    "time": ["travel_time_value", "travel_time_s", "travel_time", "time_s"],
}
TT_CHUNK_ROWS = 2_000_000
TT_ASSUME_GROUPED = False     # True = file is written route-by-route, scan can stop early

# ---------------------------------------------------------------- routing defaults
# ASSUMPTION (documented): each Amazon route is one vehicle's tour, so the data-supported
# default is 1 vehicle. The dashboard lets you raise it; it is NOT a dataset value.
DEFAULT_MAX_VEHICLES = 1
DEFAULT_SOLVER_TIME_LIMIT_S = 10
DEFAULT_TW_MODE = "soft"        # "soft" = late penalty, "hard" = windows must be met
DEFAULT_LATE_PENALTY_PER_S = 10  # cost units per second late (soft mode). Config assumption.
DEFAULT_VEHICLE_FIXED_COST = 0
MAX_STOPS_FOR_INTERACTIVE = 260  # Amazon routes have <= 238 stops

# Standard column names used internally, and accepted aliases in prepared files.
STOP_ALIASES = {
    "route_id": ["route_id", "RouteID"],
    "stop_id": ["stop_id", "StopID", "stop"],
    "type": ["type", "stop_type"],
    "lat": ["lat", "latitude"],
    "lng": ["lng", "lon", "longitude"],
    "n_packages": ["n_packages", "package_count", "num_packages"],
    "stop_volume_cm3": ["stop_volume_cm3", "total_volume_cm3", "volume_cm3", "demand_volume_cm3", "demand"],
    "stop_service_time_s": ["stop_service_time_s", "total_service_time_seconds", "service_time_s", "service_time_seconds"],
    "has_time_window": ["has_time_window", "has_tw"],
    "actual_position": ["actual_position", "sequence_position"],
}
ROUTE_ALIASES = {
    "route_id": ["route_id", "RouteID"],
    "station_code": ["station_code"],
    "executor_capacity_cm3": ["executor_capacity_cm3", "vehicle_capacity_cm3", "capacity_cm3"],
    "departure_hour": ["departure_hour"],
    "n_stops": ["n_stops", "n_stops_json"],
    "n_packages": ["n_packages"],
    "route_score": ["route_score"],
}
TW_ALIASES = {
    "route_id": ["route_id"],
    "stop_id": ["stop_id"],
    "tw_start_s": ["tw_start_s", "tw_start_seconds", "window_start_s"],
    "tw_end_s": ["tw_end_s", "tw_end_seconds", "window_end_s"],
}

# --- kept from stage 2 (used by src/data_validation.py and src/inspect_travel_times.py)
PREPROCESSED_DIR = PREPARED_DIR / "amazon_last_mile_preprocessing"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
TRAVEL_TIMES_JSON = RAW_DIR / "travel_times.json"


def ensure_dirs() -> None:
    for d in (MODELS_DIR, RESULTS_DIR, FIGURES_DIR, LOGS_DIR, CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)

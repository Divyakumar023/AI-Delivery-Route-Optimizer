import json
import pandas as pd
import pytest
import config
from src import data_loader as dl
from src.utils import MissingInputError


def _write_stops(path):
    pd.DataFrame({"route_id": ["R1"] * 3, "stop_id": ["ST", "NA", "AB"], "type": ["Station", "Dropoff", "Dropoff"],
                  "lat": [1.0, 1.01, 1.02], "lng": [2.0, 2.01, 2.02], "stop_volume_cm3": [0, 10, 20],
                  "stop_service_time_s": [0, 30, 40]}).to_csv(path, index=False)


def test_NA_stop_id_is_not_treated_as_missing(isolated_config):
    _write_stops(isolated_config / "stops_with_features.csv")
    st = dl.load_stops_std()
    assert st["stop_id"].isna().sum() == 0 and "NA" in set(st["stop_id"])


def test_missing_file_message_names_file_and_setting(isolated_config):
    with pytest.raises(MissingInputError) as e:
        dl.load_stops_std()
    assert "PREPARED_DIR" in str(e.value) and "ortools_stops_prepared.csv" in str(e.value)


def test_missing_required_column(isolated_config):
    pd.DataFrame({"route_id": ["R"], "stop_id": ["a"]}).to_csv(isolated_config / "stops_with_features.csv", index=False)
    with pytest.raises(MissingInputError):
        dl.load_stops_std()


def test_build_instance_and_errors(isolated_config):
    _write_stops(isolated_config / "stops_with_features.csv")
    pd.DataFrame({"route_id": ["R1"], "executor_capacity_cm3": [100.0]}).to_csv(isolated_config / "routes_preprocessed.csv", index=False)
    st, rt = dl.load_stops_std(), dl.load_routes_std()
    inst = dl.build_instance("R1", st, rt)
    assert inst.n == 3 and inst.node_ids[0] == "ST" and inst.has_capacity and not inst.has_tw
    with pytest.raises(ValueError):
        dl.build_instance("nope", st, rt)
    with pytest.raises(ValueError):
        dl.build_instance("R1", st.iloc[0:0], rt)


def test_time_windows_loaded_only_if_file_present(isolated_config):
    _write_stops(isolated_config / "stops_with_features.csv")
    st = dl.load_stops_std()
    assert dl.build_instance("R1", st).has_tw is False
    pd.DataFrame({"route_id": ["R1"], "stop_id": ["AB"], "tw_start_s": [0], "tw_end_s": [900]}).to_csv(isolated_config / "stop_time_windows.csv", index=False)
    inst = dl.build_instance("R1", st)
    assert inst.has_tw and inst.tw[2] == (0.0, 900.0)


def test_time_windows_with_missing_bounds_are_ignored(isolated_config):
    _write_stops(isolated_config / "stops_with_features.csv")
    pd.DataFrame({
        "route_id": ["R1", "R1"],
        "stop_id": ["NA", "AB"],
        "window_start_utc": [None, "2020-01-01 01:00:00"],
        "window_end_utc": [None, "2020-01-01 02:00:00"],
    }).to_csv(isolated_config / "stop_time_windows.csv", index=False)
    routes = pd.DataFrame({
        "route_id": ["R1"],
        "date_YYYY_MM_DD": ["2020-01-01"],
        "departure_time_utc": ["00:00:00"],
    })

    inst = dl.build_instance("R1", dl.load_stops_std(), routes)

    assert inst.has_tw
    assert inst.tw == [None, None, (3600.0, 7200.0)]


def test_parse_scaling_metadata_variants():
    m = dl.parse_scaling_metadata({"feature_columns": ["a", "b"], "scaler": {"mean": [1, 2], "scale": [3, 4]},
                                   "target_mean": 10, "target_std": 2})
    assert m["feature_mean"] == {"a": 1, "b": 2} and m["target_scaled"] and m["target_scale"] == 2


def test_leakage_guard(isolated_config):
    df = pd.DataFrame({"route_id": [1, 2], "f": [0.1, 0.2], "travel_time_value": [1.0, 2.0]})
    for n in ("dnn_train_ready.csv",):
        df.to_csv(isolated_config / n, index=False)
    meta = {"feature_columns": ["route_id", "f"], "target_column": "travel_time_value"}
    with pytest.raises(dl.MetadataError):
        dl.load_dnn_split("train", meta)

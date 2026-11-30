"""Integration: (synthetic-trained) DNN -> directed matrix -> algorithms -> dashboard."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest
import config
from src import pipeline
from src.predict import TravelTimePredictor
from tests.conftest import make_line_instance
from tests.dnn_model_cases import _synthetic_prepared


def _train_in_worker():
    env = os.environ.copy()
    env.update({
        "PREPARED_DIR": str(config.PREPARED_DIR),
        "MODELS_DIR": str(config.MODELS_DIR),
        "OUTPUTS_DIR": str(config.OUTPUTS_DIR),
    })
    subprocess.run(
        [sys.executable, "-m", "src.train_model", "--epochs", "2", "--batch-size", "64"],
        cwd=config.PROJECT_ROOT,
        env=env,
        check=True,
    )


def test_dnn_matrix_feeds_all_algorithms(isolated_config):
    _synthetic_prepared(isolated_config)
    _train_in_worker()
    inst = make_line_instance(8)
    plan = pipeline.get_cost_matrix(inst, "dnn", TravelTimePredictor(config.MODEL_PATH))
    ev = pipeline.get_cost_matrix(inst, "haversine")
    sols = pipeline.run_algorithms(inst, plan, pipeline.ALGORITHMS, 1, 1, eval_cm=ev)
    assert set(sols) == set(pipeline.ALGORITHMS)
    assert all(s.metrics["cost_unit"] == "metres" and s.metrics["n_stops_served"] == 8 for s in sols.values())
    pipeline.log_run(inst, "dnn", "haversine", sols, 1)
    assert len(pd.read_csv(config.COMPARISON_LOG)) == 3


def test_dashboard_predict_button(isolated_config):
    _synthetic_prepared(isolated_config)
    _train_in_worker()
    pd.DataFrame({"route_id": ["R1"] * 4, "stop_id": ["ST", "a", "b", "c"], "type": ["Station"] + ["Dropoff"] * 3,
                  "lat": [0, 0, 0, 0], "lng": [0, .01, .02, .03]}).to_csv(isolated_config / "stops_with_features.csv", index=False)
    pd.DataFrame({"route_id": ["R1"]}).to_csv(isolated_config / "routes_preprocessed.csv", index=False)
    st.cache_data.clear(); st.cache_resource.clear()
    at = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=120); at.run()
    at.sidebar.radio[0].set_value("Travel-Time Prediction").run()
    assert not at.exception
    [b for b in at.button if b.label == "Predict travel time"][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Predicted travel time" in m.value for m in at.markdown)

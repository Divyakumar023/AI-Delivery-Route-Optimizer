"""Dashboard start-up tests with Streamlit's AppTest (no browser)."""
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
import config

PAGES = ["Home", "Dataset Overview", "Travel-Time Prediction", "Route Optimization", "Route Map",
         "Baseline Comparison", "Model Evaluation", "Performance Analytics", "About"]


def _run(page):
    st.cache_data.clear(); st.cache_resource.clear()
    at = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=90)
    at.run()
    at.sidebar.radio[0].set_value(page).run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_with_missing_data(isolated_config, page):
    """No prepared files at all -> pages must show messages, never a traceback."""
    at = _run(page)
    assert not at.exception, [e.value for e in at.exception]


def test_optimize_button_runs_real_optimization(isolated_config, monkeypatch):
    from src import visualization

    def mock_road_legs(coordinates):
        return tuple(((coordinates[i], coordinates[i + 1]), 1000.0) for i in range(len(coordinates) - 1))

    def mock_route_options(instance, origin, destination):
        geometry = (
            (float(instance.lat[origin]), float(instance.lng[origin])),
            (float(instance.lat[origin]) + 0.001, float(instance.lng[destination])),
            (float(instance.lat[destination]), float(instance.lng[destination])),
        )
        return (visualization.RoadRouteOption("Main route (OSRM primary)", geometry, 1000.0, 120.0),)

    map_builds = []
    real_build_route_map = visualization.build_route_map

    def track_map_build(*args, **kwargs):
        map_builds.append(True)
        return real_build_route_map(*args, **kwargs)

    monkeypatch.setattr(visualization, "_road_legs", mock_road_legs)
    monkeypatch.setattr(visualization, "get_road_route_options", mock_route_options)
    monkeypatch.setattr(visualization, "build_route_map", track_map_build)
    pd.DataFrame({"route_id": ["R1"] * 5, "stop_id": ["ST", "a", "b", "c", "d"],
                  "type": ["Station"] + ["Dropoff"] * 4, "lat": [0, 0, 0, 0, 0],
                  "lng": [0, .01, .02, .03, .04], "stop_volume_cm3": [0, 5, 5, 5, 5],
                  "stop_service_time_s": [0, 30, 30, 30, 30]}).to_csv(isolated_config / "stops_with_features.csv", index=False)
    pd.DataFrame({"route_id": ["R1"], "executor_capacity_cm3": [100.0]}).to_csv(isolated_config / "routes_preprocessed.csv", index=False)
    at = _run("Route Optimization")
    assert not at.exception
    at.slider[0].set_value(1)
    [b for b in at.button if b.label == "Optimize route"][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert "last_run" in at.session_state
    assert set(at.session_state["last_run"]["sols"]) == {"Nearest Neighbor", "Clarke-Wright Savings", "OR-Tools"}
    for page in ("Route Map", "Baseline Comparison"):
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, [e.value for e in at.exception]
        if page == "Route Map":
            assert len(at.tabs) == 3
            assert any("No alternative road route available" in message.value for message in at.info)

    successful_map_builds = len(map_builds)

    def fail_route_options(*args, **kwargs):
        raise visualization.RoadRoutingError("Simulated OSRM failure.")

    monkeypatch.setattr(visualization, "get_road_route_options", fail_route_options)
    at.sidebar.radio[0].set_value("Baseline Comparison").run()
    at.sidebar.radio[0].set_value("Route Map").run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(map_builds) == successful_map_builds
    assert any("Simulated OSRM failure" in message.value for message in at.error)

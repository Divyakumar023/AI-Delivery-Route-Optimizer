"""Stage-2 validation: checks every assumption the later stages depend on.
Run:  python -m src.data_validation
Writes outputs/results/validation_report.json and prints a PASS/FAIL table."""
import json
import sys

import numpy as np
import pandas as pd

import config
from src import data_loader as dl


def run() -> dict:
    checks = []

    def add(name, ok, detail=""):
        checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": str(detail)})

    routes = dl.load_routes()
    stops = dl.load_stops()
    split = dl.load_split()

    add("routes: 6112 rows", len(routes) == 6112, len(routes))
    add("stops: 904,527 rows", len(stops) == 904527, len(stops))
    add("stop_id has no NaN (NA-bug fixed)", stops["stop_id"].isna().sum() == 0, stops["stop_id"].isna().sum())
    add("(route_id, stop_id) unique", not stops.duplicated(["route_id", "stop_id"]).any())
    add("exactly one Station (depot) per route",
        (stops[stops.type == "Station"].groupby("route_id").size() == 1).all()
        and stops[stops.type == "Station"].route_id.nunique() == routes.route_id.nunique())
    add("lat/lng in valid range", stops.lat.between(-90, 90).all() and stops.lng.between(-180, 180).all())
    add("split covers all routes, no overlap",
        set(split.route_id) == set(routes.route_id) and split.route_id.is_unique, split.split.value_counts().to_dict())
    add("split has NO validation set (needs one for DNN)", "val" in set(split.split), "only train/test exist")
    add("vehicle capacity present", routes.executor_capacity_cm3.notna().all(),
        routes.executor_capacity_cm3.unique().tolist())
    add("depot has zero demand", (stops[stops.type == "Station"].stop_volume_cm3 == 0).all())
    add("max stop demand <= capacity (CVRP feasible)",
        (stops.merge(routes[["route_id", "executor_capacity_cm3"]], on="route_id")
         .eval("stop_volume_cm3 <= executor_capacity_cm3")).all())
    tw_share = float(stops.has_time_window.mean())
    add("time windows: sparse (info only)", True, f"{tw_share:.1%} of stops have a window; windows are absolute UTC "
                                                   f"datetimes in package_data, need conversion to seconds-from-departure")
    add("route_score class balance (info)", True, routes.route_score.value_counts().to_dict())
    add("travel_times.json available (needed for DNN target)", config.TRAVEL_TIMES_JSON.exists(),
        str(config.TRAVEL_TIMES_JSON))

    rep = {"checks": checks, "n_fail": sum(c["status"] == "FAIL" for c in checks)}
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "validation_report.json").write_text(json.dumps(rep, indent=2, default=str))
    return rep


if __name__ == "__main__":
    rep = run()
    for c in rep["checks"]:
        print(f"[{c['status']}] {c['check']}  ->  {c['detail']}")
    sys.exit(0)

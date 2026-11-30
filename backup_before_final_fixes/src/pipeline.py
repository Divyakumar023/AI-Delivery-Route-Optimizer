"""Integration layer: DNN -> directed cost matrix -> OR-Tools / baselines -> saved results."""
import json
import time
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import config
from src import data_loader as dl
from src.baseline_algorithms import clarke_wright, nearest_neighbor
from src.route_optimizer import OptimizerError, solve_ortools
from src.route_utils import CostMatrix, RoutingInstance, Solution, evaluate_solution, haversine_matrix
from src.utils import MissingInputError, setup_logging

log = setup_logging("pipeline")
ALGORITHMS = ["Nearest Neighbor", "Clarke-Wright Savings", "OR-Tools"]
COST_SOURCES = {"haversine": "Straight-line distance (fallback, metres)",
                "dnn": "DNN-predicted travel time (seconds)",
                "actual": "Actual travel time from dataset (seconds)"}


def get_cost_matrix(inst: RoutingInstance, source: str, predictor=None) -> CostMatrix:
    if source == "haversine":
        return haversine_matrix(inst)
    if source == "actual":
        return dl.load_actual_matrix(inst)
    if source == "dnn":
        if predictor is None:
            from src.predict import TravelTimePredictor
            predictor = TravelTimePredictor()
        return predictor.predict_matrix(inst)
    raise ValueError(f"Unknown cost source '{source}'")


def run_algorithms(inst: RoutingInstance, plan_cm: CostMatrix, algorithms: List[str],
                   max_vehicles: int = config.DEFAULT_MAX_VEHICLES,
                   time_limit_s: int = config.DEFAULT_SOLVER_TIME_LIMIT_S,
                   tw_mode: str = config.DEFAULT_TW_MODE,
                   eval_cm: Optional[CostMatrix] = None) -> Dict[str, Solution]:
    """Plan with `plan_cm`; score every algorithm with the same evaluator under `eval_cm`
    (defaults to plan_cm). Using eval_cm='actual' while planning with 'dnn' measures how good
    DNN-planned routes really are."""
    out: Dict[str, Solution] = {}
    for name in algorithms:
        if name == "Nearest Neighbor":
            sol = nearest_neighbor(inst, plan_cm, max_vehicles)
        elif name == "Clarke-Wright Savings":
            sol = clarke_wright(inst, plan_cm, max_vehicles)
        elif name == "OR-Tools":
            sol = solve_ortools(inst, plan_cm, max_vehicles, time_limit_s, tw_mode)
        else:
            raise ValueError(f"Unknown algorithm {name}")
        if eval_cm is not None and eval_cm is not plan_cm:
            sol = evaluate_solution(inst, eval_cm, sol.routes, name, sol.runtime_s, max_vehicles)
        out[name] = sol
    return out


def solutions_to_table(sols: Dict[str, Solution]) -> pd.DataFrame:
    rows = []
    for name, s in sols.items():
        m = s.metrics
        rows.append({"algorithm": name, "cost_unit": m["cost_unit"], "total_travel_cost": m["total_travel_cost"],
                     "total_travel_time_s": m["total_travel_time_s"], "straight_line_km": m["straight_line_km"],
                     "n_vehicles": m["n_vehicles"], "runtime_s": s.runtime_s, "n_violations": m["n_violations"],
                     "late_stops": m["late_stops"], "feasible": m["feasible"],
                     "stops_served": f'{m["n_stops_served"]}/{m["n_stops_required"]}'})
    return pd.DataFrame(rows)


def log_run(inst: RoutingInstance, plan_source: str, eval_source: str, sols: Dict[str, Solution],
            max_vehicles: int) -> None:
    """Append REAL results to outputs/results/comparison_runs.csv (used by the dashboard)."""
    config.ensure_dirs()
    t = solutions_to_table(sols)
    t.insert(0, "timestamp", datetime.now().isoformat(timespec="seconds"))
    t.insert(1, "route_id", inst.route_id)
    t.insert(2, "n_stops", inst.n_customers)
    t.insert(3, "plan_source", plan_source)
    t.insert(4, "eval_source", eval_source)
    t.insert(5, "max_vehicles", max_vehicles)
    t.to_csv(config.COMPARISON_LOG, mode="a", header=not config.COMPARISON_LOG.exists(), index=False)


def improvement_pct(baseline: float, ours: float) -> Optional[float]:
    return None if baseline in (0, None) else 100.0 * (baseline - ours) / baseline


def sequence_table(inst: RoutingInstance, sol: Solution) -> pd.DataFrame:
    """Delivery sequence per vehicle with load and time-window info (all from real data)."""
    rows = []
    for v, r in enumerate(sol.routes, 1):
        load = 0
        for order, n in enumerate(r, 1):
            load += int(inst.demand[n]) if inst.demand is not None else 0
            w = inst.tw[n] if inst.tw is not None else None
            rows.append({"vehicle": v, "order": order, "stop_id": inst.node_ids[n], "lat": inst.lat[n],
                         "lng": inst.lng[n],
                         "volume_cm3": int(inst.demand[n]) if inst.demand is not None else None,
                         "cumulative_load_cm3": load if inst.demand is not None else None,
                         "service_s": float(inst.service_s[n]) if inst.service_s is not None else None,
                         "window_start_s": w[0] if w else None, "window_end_s": w[1] if w else None})
    return pd.DataFrame(rows)

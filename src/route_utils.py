"""Routing data structures and the ONE shared evaluator used for every algorithm.

Using the same evaluator for Nearest Neighbor, Clarke-Wright and OR-Tools is what makes
the comparison fair: all three are scored by identical rules.

Conventions
-----------
* Node 0 is always the depot (Station). A route is a list of node indices WITHOUT the depot;
  the vehicle implicitly starts and ends at node 0.
* CostMatrix.unit is 'seconds' (actual or DNN travel time) or 'metres' (straight-line fallback).
  Time windows / service times are only simulated when unit == 'seconds'.
* Time-window values are seconds since route departure.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from src.utils import haversine_m


@dataclass
class RoutingInstance:
    route_id: str
    node_ids: List[str]                    # index 0 = depot
    lat: np.ndarray
    lng: np.ndarray
    demand: Optional[np.ndarray] = None    # cm3 per node (int); None = capacity not modelled
    capacity: Optional[int] = None         # vehicle volume (cm3); None = capacity not modelled
    service_s: Optional[np.ndarray] = None # service time per node; None = not modelled
    tw: Optional[List[Optional[tuple]]] = None   # (start_s, end_s) or None per node
    departure_hour: Optional[float] = None
    station_code: Optional[str] = None
    types: Optional[List[str]] = None
    n_packages: Optional[np.ndarray] = None
    notes: List[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.node_ids)

    @property
    def n_customers(self) -> int:
        return self.n - 1

    @property
    def has_capacity(self) -> bool:
        return self.demand is not None and self.capacity is not None

    @property
    def has_tw(self) -> bool:
        return self.tw is not None and any(t is not None for t in self.tw)


@dataclass
class CostMatrix:
    matrix: np.ndarray       # int64, directed, matrix[i][j] = cost of travelling i -> j
    unit: str                # 'seconds' | 'metres'
    source: str              # 'actual' | 'dnn' | 'haversine'

    @property
    def is_time(self) -> bool:
        return self.unit == "seconds"

    @property
    def label(self) -> str:
        return {"actual": "Actual travel times (dataset)", "dnn": "DNN-predicted travel times",
                "haversine": "Straight-line (haversine) distance, metres - NOT road distance"}[self.source]


@dataclass
class Solution:
    algorithm: str
    routes: List[List[int]]
    runtime_s: float
    metrics: Dict
    status: str = "ok"


def haversine_matrix(inst: RoutingInstance) -> CostMatrix:
    d = haversine_m(inst.lat[:, None], inst.lng[:, None], inst.lat[None, :], inst.lng[None, :])
    return CostMatrix(np.rint(d).astype(np.int64), "metres", "haversine")


def straight_line_m(inst: RoutingInstance, i: int, j: int) -> float:
    return float(haversine_m(inst.lat[i], inst.lng[i], inst.lat[j], inst.lng[j]))


def simulate_route(inst: RoutingInstance, cm: CostMatrix, route: List[int]) -> Dict:
    """Walk a route once and report load, travel cost, time and time-window lateness."""
    c = cm.matrix
    prev, travel, t = 0, 0, 0.0
    late_stops, late_total, load = 0, 0.0, 0
    for node in route:
        travel += int(c[prev][node])
        if cm.is_time:
            t += c[prev][node]
            if inst.tw is not None and inst.tw[node] is not None:
                s, e = inst.tw[node]
                t = max(t, s)
                if t > e:
                    late_stops += 1
                    late_total += t - e
            if inst.service_s is not None:
                t += inst.service_s[node]
        if inst.demand is not None:
            load += int(inst.demand[node])
        prev = node
    if route:
        travel += int(c[prev][0])
        if cm.is_time:
            t += c[prev][0]
    return {"travel": travel, "duration": float(t) if cm.is_time else None, "load": load,
            "late_stops": late_stops, "late_total": float(late_total)}


def evaluate_solution(inst: RoutingInstance, cm: CostMatrix, routes: List[List[int]], algorithm: str,
                      runtime_s: float, max_vehicles: Optional[int] = None,
                      status: str = "ok") -> Solution:
    """Score a set of routes under cost matrix `cm` with identical rules for every algorithm."""
    routes = [r for r in routes if r]
    visited = [n for r in routes for n in r]
    required = set(range(1, inst.n))
    missing = sorted(required - set(visited))
    dups = len(visited) - len(set(visited))
    travel = duration = 0.0
    late_stops = 0
    late_total = 0.0
    cap_viol_routes, cap_excess, dist_m = 0, 0, 0.0
    summaries = []
    for k, r in enumerate(routes, 1):
        s = simulate_route(inst, cm, r)
        travel += s["travel"]
        if s["duration"] is not None:
            duration += s["duration"]
        late_stops += s["late_stops"]
        late_total += s["late_total"]
        seq = [0] + r + [0]
        d = sum(straight_line_m(inst, a, b) for a, b in zip(seq[:-1], seq[1:]))
        dist_m += d
        over = max(0, s["load"] - inst.capacity) if inst.has_capacity else 0
        if over > 0:
            cap_viol_routes += 1
            cap_excess += over
        summaries.append({"vehicle": k, "stops": len(r), "load_cm3": s["load"],
                          "capacity_cm3": inst.capacity, "travel_cost": s["travel"],
                          "duration_s": s["duration"], "late_stops": s["late_stops"],
                          "straight_line_km": d / 1000.0})
    violations = []
    if missing:
        violations.append(f"{len(missing)} stop(s) not served")
    if dups:
        violations.append(f"{dups} stop(s) visited more than once")
    if cap_viol_routes:
        violations.append(f"capacity exceeded on {cap_viol_routes} route(s) (excess {cap_excess} cm3)")
    if late_stops:
        violations.append(f"{late_stops} late stop(s), {late_total:.0f}s total lateness")
    if max_vehicles is not None and len(routes) > max_vehicles:
        violations.append(f"{len(routes)} vehicles used, limit is {max_vehicles}")
    metrics = {
        "n_vehicles": len(routes), "n_stops_required": inst.n_customers,
        "n_stops_served": len(set(visited)), "total_travel_cost": float(travel),
        "cost_unit": cm.unit, "cost_source": cm.source,
        "total_travel_time_s": float(travel) if cm.is_time else None,
        "total_duration_s": float(duration) if cm.is_time else None,
        "straight_line_km": dist_m / 1000.0,
        "late_stops": late_stops, "total_lateness_s": late_total,
        "capacity_violations": cap_viol_routes, "violations": violations,
        "n_violations": len(violations), "feasible": len(violations) == 0,
        "vehicle_summaries": summaries,
    }
    return Solution(algorithm, routes, runtime_s, metrics, status)

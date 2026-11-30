"""Baseline routing heuristics: Nearest Neighbor and Clarke-Wright Savings.

Both work on the SAME RoutingInstance + CostMatrix as OR-Tools and are scored by the SAME
evaluator (route_utils.evaluate_solution). Both honour vehicle capacity when it is available.
Time windows are checked heuristically (lateness-aware) when the cost matrix is in seconds.
"""
import time
from typing import List, Optional

import numpy as np

from src.route_utils import CostMatrix, RoutingInstance, Solution, evaluate_solution, simulate_route


def _fits(inst: RoutingInstance, load: int, node: int) -> bool:
    return (not inst.has_capacity) or load + int(inst.demand[node]) <= inst.capacity


def nearest_neighbor(inst: RoutingInstance, cm: CostMatrix, max_vehicles: Optional[int] = None) -> Solution:
    """Start at the depot, repeatedly go to the cheapest unvisited stop that still fits in the
    vehicle (and, if possible, can be reached before its time window closes). When nothing fits,
    return to the depot and start a new route."""
    t0 = time.perf_counter()
    c = cm.matrix
    unvisited = set(range(1, inst.n))
    routes: List[List[int]] = []
    while unvisited:
        route, load, cur, t = [], 0, 0, 0.0
        while True:
            cand = [j for j in unvisited if _fits(inst, load, j)]
            if not cand:
                break
            if cm.is_time and inst.tw is not None:
                def arrive(j):
                    a = t + c[cur][j]
                    return max(a, inst.tw[j][0]) if inst.tw[j] else a
                on_time = [j for j in cand if inst.tw[j] is None or arrive(j) <= inst.tw[j][1]]
                cand = on_time or cand          # prefer on-time stops, else nearest anyway
            nxt = min(cand, key=lambda j: c[cur][j])
            if cm.is_time:
                t += c[cur][nxt]
                if inst.tw is not None and inst.tw[nxt]:
                    t = max(t, inst.tw[nxt][0])
                if inst.service_s is not None:
                    t += inst.service_s[nxt]
            load += int(inst.demand[nxt]) if inst.demand is not None else 0
            route.append(nxt)
            unvisited.discard(nxt)
            cur = nxt
        if not route:   # a single stop larger than the vehicle: cannot be served feasibly
            j = min(unvisited)
            route = [j]
            unvisited.discard(j)
        routes.append(route)
    return evaluate_solution(inst, cm, routes, "Nearest Neighbor", time.perf_counter() - t0, max_vehicles)


def clarke_wright(inst: RoutingInstance, cm: CostMatrix, max_vehicles: Optional[int] = None,
                  time_aware: bool = True) -> Solution:
    """Clarke-Wright Savings for a DIRECTED matrix.
    Start with one depot->i->depot route per stop. Joining route A (ending at i) before route B
    (starting at j) saves  s(i,j) = c[i][0] + c[0][j] - c[i][j].  Merge in decreasing saving order
    when capacity allows (and, if time_aware, lateness does not increase)."""
    t0 = time.perf_counter()
    c = cm.matrix
    n = inst.n
    route_of = {i: [i] for i in range(1, n)}        # node -> the list object holding its route
    load = {id(r): (int(inst.demand[r[0]]) if inst.demand is not None else 0) for r in route_of.values()}
    ii, jj = np.meshgrid(np.arange(1, n), np.arange(1, n), indexing="ij")
    mask = ii != jj
    i_arr, j_arr = ii[mask], jj[mask]
    sav = c[i_arr, 0] + c[0, j_arr] - c[i_arr, j_arr]
    order = np.argsort(-sav, kind="stable")
    use_tw = time_aware and cm.is_time and inst.tw is not None

    def lateness(r):
        return simulate_route(inst, cm, r)["late_total"]

    for k in order:
        if sav[k] <= 0:
            break
        i, j = int(i_arr[k]), int(j_arr[k])
        ra, rb = route_of[i], route_of[j]
        if ra is rb or ra[-1] != i or rb[0] != j:
            continue
        if inst.has_capacity and load[id(ra)] + load[id(rb)] > inst.capacity:
            continue
        merged = ra + rb
        if use_tw and lateness(merged) > lateness(ra) + lateness(rb) + 1e-9:
            continue
        load[id(merged)] = load[id(ra)] + load[id(rb)]
        for node in merged:
            route_of[node] = merged
    seen, routes = set(), []
    for r in route_of.values():
        if id(r) not in seen:
            seen.add(id(r))
            routes.append(r)
    return evaluate_solution(inst, cm, routes, "Clarke-Wright Savings", time.perf_counter() - t0, max_vehicles)

"""Google OR-Tools vehicle routing (CVRP, optionally with time windows and service times).

Modelled only when the data supports it:
  * capacity    -> RoutingInstance.has_capacity (stop volumes + vehicle capacity)
  * time dim.   -> CostMatrix is in seconds (actual or DNN); service times added if present
  * time windows-> RoutingInstance.has_tw. 'hard' = must be met; 'soft' = lateness penalty
Vehicle count is a CONFIG ASSUMPTION (max_vehicles), not a dataset value.
"""
import time
from typing import Optional

import config
from src.route_utils import CostMatrix, RoutingInstance, Solution, evaluate_solution


class OptimizerError(RuntimeError):
    """Raised with a user-friendly message when OR-Tools cannot produce a solution."""


def solve_ortools(inst: RoutingInstance, cm: CostMatrix, max_vehicles: int = config.DEFAULT_MAX_VEHICLES,
                  time_limit_s: int = config.DEFAULT_SOLVER_TIME_LIMIT_S,
                  tw_mode: str = config.DEFAULT_TW_MODE,
                  late_penalty_per_s: int = config.DEFAULT_LATE_PENALTY_PER_S,
                  vehicle_fixed_cost: int = config.DEFAULT_VEHICLE_FIXED_COST) -> Solution:
    try:
        from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    except Exception as e:  # pragma: no cover
        raise OptimizerError("Google OR-Tools is not installed. Run: pip install ortools") from e
    if max_vehicles < 1:
        raise OptimizerError("max_vehicles must be at least 1.")
    if inst.n < 2:
        raise OptimizerError("The scenario has no delivery stops.")
    if tw_mode not in ("soft", "hard"):
        raise OptimizerError("tw_mode must be 'soft' or 'hard'.")
    if inst.has_tw and tw_mode == "hard" and not cm.is_time:
        raise OptimizerError("Hard time windows require a travel-time cost matrix in seconds. Select DNN-predicted or actual travel times.")
    t0 = time.perf_counter()
    n, cost = inst.n, cm.matrix
    manager = pywrapcp.RoutingIndexManager(n, max_vehicles, 0)      # node 0 = depot, start = end
    routing = pywrapcp.RoutingModel(manager)

    def arc_cost(i, j):
        return int(cost[manager.IndexToNode(i)][manager.IndexToNode(j)])

    transit = routing.RegisterTransitCallback(arc_cost)
    routing.SetArcCostEvaluatorOfAllVehicles(transit)
    if vehicle_fixed_cost:
        routing.SetFixedCostOfAllVehicles(int(vehicle_fixed_cost))

    if inst.has_capacity:                                            # --- capacity dimension
        def demand_cb(i):
            return int(inst.demand[manager.IndexToNode(i)])
        d = routing.RegisterUnaryTransitCallback(demand_cb)
        routing.AddDimensionWithVehicleCapacity(d, 0, [int(inst.capacity)] * max_vehicles, True, "Capacity")

    if cm.is_time:                                                   # --- time dimension
        svc = inst.service_s
        horizon = int(cost.max()) * n + (int(svc.sum()) if svc is not None else 0)
        if inst.has_tw:
            horizon = max(horizon, int(max(t[1] for t in inst.tw if t)) + 1)
        horizon = max(horizon, 1)

        def time_cb(i, j):
            a, b = manager.IndexToNode(i), manager.IndexToNode(j)
            return int(cost[a][b] + (svc[a] if svc is not None else 0))
        tcb = routing.RegisterTransitCallback(time_cb)
        routing.AddDimension(tcb, horizon, horizon, False, "Time")   # slack = waiting allowed
        tdim = routing.GetDimensionOrDie("Time")
        for v in range(max_vehicles):
            tdim.CumulVar(routing.Start(v)).SetRange(0, 0)           # depart at t = 0
        if inst.has_tw:
            for node in range(1, n):
                w = inst.tw[node]
                if w is None:
                    continue
                idx = manager.NodeToIndex(node)
                s, e = int(w[0]), int(w[1])
                if tw_mode == "hard":
                    tdim.CumulVar(idx).SetRange(s, e)
                else:
                    tdim.CumulVar(idx).SetRange(s, horizon)
                    tdim.SetCumulVarSoftUpperBound(idx, e, int(late_penalty_per_s))

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.GLOBAL_CHEAPEST_ARC
        if inst.has_tw and tw_mode == "hard"
        else routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.FromSeconds(int(max(1, time_limit_s)))
    sol = routing.SolveWithParameters(params)
    if sol is None:
        hint = []
        if inst.has_capacity:
            hint.append(f"total demand {int(inst.demand.sum())} cm3 vs capacity {inst.capacity} cm3 x {max_vehicles} vehicle(s)")
        if inst.has_tw and tw_mode == "hard":
            hint.append("hard time windows may be unreachable (try soft mode)")
        raise OptimizerError("OR-Tools found no feasible solution"
                             + (": " + "; ".join(hint) if hint else "")
                             + ". Increase the vehicle limit or the time limit, or relax constraints.")
    routes = []
    for v in range(max_vehicles):
        idx, r = routing.Start(v), []
        while not routing.IsEnd(idx):
            node = manager.IndexToNode(idx)
            if node != 0:
                r.append(node)
            idx = sol.Value(routing.NextVar(idx))
        if r:
            routes.append(r)
    return evaluate_solution(inst, cm, routes, "OR-Tools", time.perf_counter() - t0, max_vehicles)

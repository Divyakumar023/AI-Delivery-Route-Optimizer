import numpy as np
from tests.conftest import make_line_instance, seconds_matrix
from src.route_utils import haversine_matrix, evaluate_solution
from src.baseline_algorithms import nearest_neighbor, clarke_wright


def test_nn_visits_all_in_line_order(line_inst):
    cm = haversine_matrix(line_inst)
    s = nearest_neighbor(line_inst, cm)
    assert s.routes == [[1, 2, 3, 4, 5, 6]]
    assert s.metrics["feasible"] and s.metrics["n_stops_served"] == 6


def test_cw_not_worse_than_star_routes(line_inst):
    cm = haversine_matrix(line_inst)
    star = sum(2 * cm.matrix[0, i] for i in range(1, line_inst.n))
    s = clarke_wright(line_inst, cm)
    assert s.metrics["total_travel_cost"] <= star
    assert s.metrics["feasible"]


def test_capacity_respected_by_both_baselines():
    inst = make_line_instance(6, demand=5, capacity=10)   # max 2 stops per vehicle
    cm = haversine_matrix(inst)
    for algo in (nearest_neighbor, clarke_wright):
        s = algo(inst, cm)
        assert s.metrics["capacity_violations"] == 0
        assert s.metrics["n_vehicles"] >= 3
        assert s.metrics["n_stops_served"] == 6


def test_oversized_stop_is_reported_not_hidden():
    inst = make_line_instance(3, demand=50, capacity=10)
    cm = haversine_matrix(inst)
    s = nearest_neighbor(inst, cm)
    assert not s.metrics["feasible"] and s.metrics["capacity_violations"] > 0


def test_time_window_lateness_is_detected():
    inst = make_line_instance(3, with_tw=True)
    inst.tw[3] = (0.0, 1.0)      # impossible: stop 3 is far away
    cm = seconds_matrix(inst)
    s = nearest_neighbor(inst, cm)
    assert s.metrics["late_stops"] >= 1 and not s.metrics["feasible"]


def test_evaluator_flags_missing_and_duplicate(line_inst):
    cm = haversine_matrix(line_inst)
    s = evaluate_solution(line_inst, cm, [[1, 2, 2, 3]], "x", 0.0)
    assert any("not served" in v for v in s.metrics["violations"])
    assert any("more than once" in v for v in s.metrics["violations"])


def test_max_vehicle_violation_reported():
    inst = make_line_instance(6, demand=5, capacity=10)
    s = nearest_neighbor(inst, haversine_matrix(inst), max_vehicles=1)
    assert any("limit is 1" in v for v in s.metrics["violations"])

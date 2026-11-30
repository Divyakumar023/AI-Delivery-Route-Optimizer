import pytest
from tests.conftest import make_line_instance, seconds_matrix
from src.route_utils import haversine_matrix
from src.route_optimizer import solve_ortools, OptimizerError
from src.baseline_algorithms import nearest_neighbor


def test_ortools_optimal_on_line(line_inst):
    cm = haversine_matrix(line_inst)
    s = solve_ortools(line_inst, cm, 1, time_limit_s=1)
    assert s.metrics["feasible"]
    assert abs(s.metrics["total_travel_cost"] - 2 * cm.matrix[0, 6]) <= 6      # out-and-back is optimal


def test_ortools_not_worse_than_nn_on_asymmetric_matrix():
    inst = make_line_instance(8)
    cm = seconds_matrix(inst)
    cm.matrix[3, 4] += 500                                  # make the matrix directional
    nn = nearest_neighbor(inst, cm)
    ort = solve_ortools(inst, cm, 1, time_limit_s=2)
    assert ort.metrics["total_travel_cost"] <= nn.metrics["total_travel_cost"]


def test_capacity_needs_more_vehicles():
    inst = make_line_instance(6, demand=5, capacity=10)
    cm = haversine_matrix(inst)
    with pytest.raises(OptimizerError):
        solve_ortools(inst, cm, 1, time_limit_s=1)          # infeasible with 1 vehicle -> clear error
    s = solve_ortools(inst, cm, 3, time_limit_s=1)
    assert s.metrics["feasible"] and s.metrics["capacity_violations"] == 0 and s.metrics["n_vehicles"] == 3


def test_hard_time_window_infeasible_and_soft_reports_lateness():
    inst = make_line_instance(3, with_tw=True)
    inst.tw[3] = (0.0, 1.0)
    cm = seconds_matrix(inst)
    with pytest.raises(OptimizerError):
        solve_ortools(inst, cm, 1, time_limit_s=1, tw_mode="hard")
    s = solve_ortools(inst, cm, 1, time_limit_s=1, tw_mode="soft")
    assert s.metrics["late_stops"] >= 1 and s.metrics["n_stops_served"] == 3


def test_time_window_respected_when_possible():
    inst = make_line_instance(3, with_tw=True)
    cm = seconds_matrix(inst)
    inst.tw[1] = (0.0, 10_000.0)
    s = solve_ortools(inst, cm, 1, time_limit_s=1, tw_mode="hard")
    assert s.metrics["late_stops"] == 0


def test_hard_time_windows_reject_distance_cost_matrix():
    inst = make_line_instance(2, with_tw=True)
    inst.tw[1] = (0.0, 10_000.0)
    with pytest.raises(OptimizerError, match="require a travel-time cost matrix"):
        solve_ortools(inst, haversine_matrix(inst), 1, time_limit_s=1, tw_mode="hard")


def test_invalid_inputs(line_inst):
    cm = haversine_matrix(line_inst)
    with pytest.raises(OptimizerError):
        solve_ortools(line_inst, cm, 0)
    with pytest.raises(OptimizerError):
        solve_ortools(line_inst, cm, 1, tw_mode="weird")

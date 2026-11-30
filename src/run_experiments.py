"""Batch experiment: run all algorithms on many routes and log real results.
Run:  python -m src.run_experiments --n-routes 20 --cost haversine --time-limit 5
(--cost dnn needs a trained model; --cost actual needs travel_times_pairs.csv)"""
import argparse

import numpy as np

import config
from src import data_loader as dl
from src import pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-routes", type=int, default=10)
    ap.add_argument("--cost", choices=list(pipeline.COST_SOURCES), default="haversine")
    ap.add_argument("--eval", choices=list(pipeline.COST_SOURCES), default=None)
    ap.add_argument("--time-limit", type=int, default=5)
    ap.add_argument("--max-vehicles", type=int, default=config.DEFAULT_MAX_VEHICLES)
    ap.add_argument("--split", choices=["test", "val", "train", "any"], default="test")
    a = ap.parse_args()
    stops, routes = dl.load_stops_std(), dl.load_routes_std()
    ids = routes.route_id.tolist()
    sp = dl.load_split_ids()
    if sp is not None and a.split != "any" and a.split in set(sp.split):
        keep = set(sp[sp.split == a.split].route_id.astype(str))
        ids = [r for r in ids if r in keep]
    rng = np.random.default_rng(config.RANDOM_SEED)
    ids = list(rng.choice(ids, size=min(a.n_routes, len(ids)), replace=False))
    predictor = None
    if "dnn" in (a.cost, a.eval):
        from src.predict import TravelTimePredictor
        predictor = TravelTimePredictor()
    for k, rid in enumerate(ids, 1):
        inst = dl.build_instance(rid, stops, routes)
        plan = pipeline.get_cost_matrix(inst, a.cost, predictor)
        ev = pipeline.get_cost_matrix(inst, a.eval, predictor) if a.eval and a.eval != a.cost else None
        sols = pipeline.run_algorithms(inst, plan, pipeline.ALGORITHMS, a.max_vehicles, a.time_limit, eval_cm=ev)
        pipeline.log_run(inst, a.cost, a.eval or a.cost, sols, a.max_vehicles)
        print(f"[{k}/{len(ids)}] {rid[-8:]} " + " | ".join(f"{n}: {s.metrics['total_travel_cost']:.0f}" for n, s in sols.items()))
    print("Saved to", config.COMPARISON_LOG)


if __name__ == "__main__":
    main()

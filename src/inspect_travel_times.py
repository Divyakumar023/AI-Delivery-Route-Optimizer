"""Memory-safe inspection of travel_times.json (streams; never loads the whole file).
Run:  python -m src.inspect_travel_times [--routes 20]
Prints structure, units evidence, zero/negative counts and asymmetry on a sample of routes."""
import argparse
import itertools

import ijson
import numpy as np

import config


def main(n_routes: int = 20):
    p = config.TRAVEL_TIMES_JSON
    if not p.exists():
        raise SystemExit(f"travel_times.json not found at {p}\n"
                         f"Copy it from almrrc2021-data-training/model_build_inputs/ into {config.RAW_DIR}")
    vals, zeros, neg, asym, n_pairs = [], 0, 0, [], 0
    with open(p, "rb") as f:
        for rid, mat in itertools.islice(ijson.kvitems(f, ""), n_routes):
            for a, row in mat.items():
                for b, t in row.items():
                    t = float(t)
                    n_pairs += 1
                    vals.append(t)
                    zeros += (t == 0 and a != b)
                    neg += t < 0
            for a in list(mat)[:30]:
                for b in list(mat)[:30]:
                    if a != b:
                        asym.append(abs(float(mat[a][b]) - float(mat[b][a])))
    v = np.array(vals)
    print(f"routes sampled: {n_routes} | pairs: {n_pairs}")
    print(f"min/median/mean/max seconds(?): {v.min():.1f} / {np.median(v):.1f} / {v.mean():.1f} / {v.max():.1f}")
    print(f"off-diagonal zero times: {zeros} | negative: {neg}")
    print(f"mean |t(a,b)-t(b,a)|: {np.mean(asym):.1f}  (>0 means directional matrix)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", type=int, default=20)
    main(ap.parse_args().routes)

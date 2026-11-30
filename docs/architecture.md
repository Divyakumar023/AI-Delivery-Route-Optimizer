# System architecture

```
 PREPARED FILES (configurable folder: config.PREPARED_DIR)
 ┌────────────────────────────┐   ┌──────────────────────────────┐   ┌───────────────────────────┐
 │ dnn_train/validation/test  │   │ routes_*.csv, stops_*.csv    │   │ travel_times_pairs.csv    │
 │ _ready.csv + scaling JSON  │   │ stop_time_windows.csv (opt.) │   │ (7.5 GB, chunk-scanned)   │
 └─────────────┬──────────────┘   └───────────────┬──────────────┘   └─────────────┬─────────────┘
               │ data_loader.py                   │ data_loader.py                 │ load_actual_matrix()
               ▼                                  ▼                                ▼
      train_model.py ──► models/*.keras     RoutingInstance (depot=0, demand,   CostMatrix 'actual'
      (train / val split,  history, metrics   capacity, service, windows)         (seconds, directed)
       test only at end)        │                    │                                │
                                ▼                    │                                │
                         predict.py ─► dnn_inference_worker.py (TensorFlow-only subprocess)
                                                   └── pairs of stops of ONE route ──► CostMatrix 'dnn' (seconds, directed)
                                                     │                  CostMatrix 'haversine' (fallback, metres)
                                                     ▼
              ┌───────────────────────┬──────────────────────────┬───────────────────────────┐
              │ Nearest Neighbor      │ Clarke-Wright Savings    │ OR-Tools (CVRP/TW)        │
              │ baseline_algorithms   │ baseline_algorithms      │ route_optimizer.py        │
              └───────────┬───────────┴────────────┬─────────────┴─────────────┬─────────────┘
                          └─────────── route_utils.evaluate_solution (ONE shared scorer) ──────┘
                                                     ▼
                  pipeline.py ─► outputs/results/comparison_runs.csv ─► app.py (Streamlit, 9 pages)
```

## Modules
| File | Role |
|---|---|
| `config.py` | all paths/defaults; env-var overrides |
| `src/data_loader.py` | schema-tolerant loaders, `build_instance`, chunked actual-matrix reader, metadata adapter |
| `src/dnn_model.py` | Keras model (128-64-32, BatchNorm, Dropout 0.2) |
| `src/dnn_inference_worker.py` | TensorFlow-only inference subprocess, isolated from OR-Tools native protobuf |
| `src/train_model.py` | training, early stopping, checkpoint, test evaluation at the very end |
| `src/evaluate_model.py` | MAE / MSE / RMSE / R², inverse target scaling |
| `src/predict.py` | feature builder, `predict_pair`, `predict_matrix` |
| `src/route_utils.py` | `RoutingInstance`, `CostMatrix`, shared evaluator |
| `src/route_optimizer.py` | OR-Tools VRP |
| `src/baseline_algorithms.py` | Nearest Neighbor, Clarke-Wright |
| `src/pipeline.py`, `src/run_experiments.py` | integration + batch experiments |
| `src/visualization.py` | Plotly charts, Folium map |
| `app.py` | dashboard |

## Fair-comparison rules
Same instance, same cost matrix, same capacity, same vehicle limit, one evaluator. Optionally plan with the DNN matrix and
score with actual times to measure the real value of the DNN.

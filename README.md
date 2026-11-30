<<<<<<< HEAD
# AI-Delivery-Route-Optimizer
AI-Based Intelligent Delivery Route Optimization System using Deep Neural Networks and Google OR-Too
=======
# AI-Based Intelligent Delivery Route Optimization System

A DNN predicts travel time between delivery stops; Google OR-Tools turns those predictions into delivery routes; the result is
compared with Nearest Neighbor and Clarke-Wright Savings in a Streamlit dashboard. Dataset: Amazon Last Mile Routing Research
Challenge (https://registry.opendata.aws/amazon-last-mile-challenges/). **No results are shipped with this project:** every number
shown is produced on your machine from your prepared files.

## 1. Problem and objectives
Last-mile delivery dominates logistics cost. Classical routing uses fixed geometric costs. Objectives: (1) learn travel time with a DNN,
(2) optimise routes with OR-Tools using the learned directed matrix, (3) compare with two classical heuristics, (4) present it interactively.

## 2. Methodology (short)
1. Prepared data (done outside this project) -> `dnn_*_ready.csv` + `dnn_scaling_metadata.json`.
2. DNN regression: Input -> Dense128 -> BatchNorm -> ReLU -> Dropout0.2 -> Dense64 -> BatchNorm -> ReLU -> Dropout0.2 -> Dense32 -> ReLU -> Dense1;
   Adam, MSE, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau (extra), seed 42. Validation file = model selection; test file used once, after training.
3. Per route, feature arrays are sent to a TensorFlow-only worker process, which predicts all n×n directed pair times in batches -> `CostMatrix`.
4. OR-Tools: capacity dimension (if volumes+capacity exist), time dimension with service times, time windows (soft or hard) if supplied.
5. Nearest Neighbor and Clarke-Wright (directed savings) on the same matrix/constraints; one shared evaluator scores all three.

## 3. Install (macOS, Python 3.11)
```bash
cd AI_Delivery_Route_Optimizer
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -c "import tensorflow as tf; print('TensorFlow', tf.__version__)"
python -c "import ortools, streamlit; print('OR-Tools', ortools.__version__, 'Streamlit', streamlit.__version__)"
```
Keep TensorFlow and OR-Tools imports in separate processes on macOS; their native protobuf libraries can conflict when loaded together.
Apple Silicon: the normal `tensorflow` wheel works on Python 3.11; if the import fails, run `pip install --upgrade tensorflow` and re-check.
(Tested here on Linux/Python 3.12 with TF 2.21, Keras 3.15, OR-Tools 9.15, Streamlit 1.67 - **not yet on your Mac**.)

## 4. Connect your prepared data
Put files in `data/processed/` (or any folder: `export PREPARED_DIR=/path/to/cleaned_data`). Names are searched in this order:

| Purpose | File(s) | Required columns |
|---|---|---|
| DNN train/val/test | `dnn_train_ready.csv`, `dnn_validation_ready.csv`, `dnn_test_ready.csv` | feature columns + `travel_time_value` (scaled) |
| Scaling info | `dnn_scaling_metadata.json` | `feature_columns`, `target_column`, feature mean/scale, `target_mean`, `target_std` (see `parse_scaling_metadata`) |
| Routes | `routes_preprocessed.csv` or `cleaned_dataset.csv` | `route_id`, `executor_capacity_cm3`; optional `departure_hour`, `n_packages`, `route_score` |
| Stops | `ortools_stops_prepared.csv`, `stops_with_features.csv` or `cleaned_stops.csv.gz` | `route_id, stop_id, type ('Station' = depot), lat, lng`; optional `stop_volume_cm3, stop_service_time_s, n_packages` |
| Time windows (optional) | `stop_time_windows.csv` | `route_id, stop_id, tw_start_s, tw_end_s` (seconds since route departure) |
| Actual times (optional) | `travel_times_pairs.csv` | route, origin stop, destination stop, `travel_time_value` (names in `config.TT_COLUMN_CANDIDATES`) |
| Split (optional) | `split_route_ids.csv` | `route_id, split` |

If a column or file differs, edit **one place**: `config.py` aliases, or `data_loader.parse_scaling_metadata`. Missing items produce a message
naming the file and the setting - never fake data. Stop code `"NA"` is preserved (pandas would otherwise read it as missing).
DNN feature names the builder can create from a route: see the docstring of `src/predict.py`. Features must not include route IDs, stop sequence or route score (guarded in code).

## 5. Run
```bash
python -m src.train_model --epochs 100 --batch-size 512     # train; writes models/ and outputs/results/
python -m src.evaluate_model                                # re-evaluate saved model on the test file
python -m src.run_experiments --n-routes 20 --cost dnn --eval actual --time-limit 5   # batch comparison (needs the files above)
python -m src.run_experiments --n-routes 20 --cost haversine                          # works with routes/stops files only
streamlit run app.py                                        # dashboard
python -m pytest tests -q                                   # software unit tests (synthetic fixtures, not project data)
```
Dashboard pages: Home, Dataset Overview, Travel-Time Prediction, Route Optimization, Route Map, Baseline Comparison, Model Evaluation,
Performance Analytics, About.

## 6. Evaluation methodology
DNN: MAE, MSE, RMSE, R² in seconds on the held-out test file. Routing: total travel cost, vehicles, constraint violations, runtime,
percentage improvement `(baseline - OR-Tools)/baseline`. Cost units are never mixed (metres vs seconds are separate groups).
Best practice for the report: plan with `dnn`, score with `actual` (`--cost dnn --eval actual`).

## 7. Assumptions and limitations
* **Vehicle count is an assumption**, default 1 (an Amazon route is one vehicle's tour); change it in the UI. Multi-vehicle results show capacity effects only.
* **Haversine costs are straight-line metres**, a labelled fallback, not road distance; time windows/service are not simulated in that mode.
* Delivery priorities are not in the dataset -> not modelled. Time windows only if `stop_time_windows.csv` is provided.
* Soft time-window penalty (`DEFAULT_LATE_PENALTY_PER_S`) is a configuration choice, not a data value.
* `Actual` matrices require the 7.5 GB CSV to be scanned once per route (cached afterwards); set `TT_ASSUME_GROUPED=True` if the file is grouped by route.
* The map draws straight segments between stops, not road geometry.
* OR-Tools is a heuristic solver with a time limit: it is not guaranteed optimal and may not beat Clarke-Wright on every route; the dashboard reports what actually happens.
>>>>>>> 7759b7d (1st Push)

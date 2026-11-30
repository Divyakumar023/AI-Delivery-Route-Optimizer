"""AI-Based Intelligent Delivery Route Optimization System - Streamlit dashboard.
Run:  streamlit run app.py
Every number shown comes from loaded files or real computation; missing inputs produce messages."""
import json
import traceback

import numpy as np
import pandas as pd
import streamlit as st

import config
from src import data_loader as dl
from src import evaluate_model as ev
from src import pipeline, utils, visualization as viz
from src.route_optimizer import OptimizerError
from src.utils import MissingInputError, fmt_seconds

log = utils.setup_logging("app")
st.set_page_config(page_title="AI Delivery Route Optimizer", page_icon="🚚", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
.kpi {background: linear-gradient(135deg,#1e3a8a,#2563eb); color:#fff; padding:16px 18px; border-radius:14px;
      box-shadow:0 2px 8px rgba(0,0,0,.15);} .kpi .v{font-size:1.7rem;font-weight:700;} .kpi .l{opacity:.85;font-size:.85rem;}
.kpi.gray{background:linear-gradient(135deg,#475569,#64748b);} .kpi.green{background:linear-gradient(135deg,#047857,#10b981);}
h1,h2,h3{letter-spacing:-.01em}
</style>""", unsafe_allow_html=True)


def kpi(col, label, value, style=""):
    col.markdown(f'<div class="kpi {style}"><div class="v">{value}</div><div class="l">{label}</div></div>',
                 unsafe_allow_html=True)


def friendly_error(e: Exception, where: str):
    """Show a short message to the user; keep the traceback in outputs/logs/app.log."""
    log.error("%s: %s\n%s", where, e, traceback.format_exc())
    if isinstance(e, (MissingInputError, FileNotFoundError, OptimizerError, ValueError)):
        st.error(str(e))
    else:
        st.error(f"{where} failed ({type(e).__name__}). Details were written to outputs/logs/app.log.")


# ----------------------------------------------------------------------------- cached loaders
@st.cache_data(show_spinner="Loading routes...")
def get_routes():
    return dl.load_routes_std()


@st.cache_data(show_spinner="Loading stops...")
def get_stops():
    return dl.load_stops_std()


@st.cache_data
def get_split():
    return dl.load_split_ids()


@st.cache_resource(show_spinner="Loading trained DNN...")
def get_predictor():
    from src.predict import TravelTimePredictor
    return TravelTimePredictor()


def try_load(fn):
    try:
        return fn(), None
    except Exception as e:      # missing files etc. -> message instead of traceback
        log.error("load failed: %s", e)
        return None, str(e)


def model_available() -> bool:
    return config.MODEL_PATH.exists() and utils.find_prepared_file("scaling_meta", required=False) is not None


def actual_available() -> bool:
    return utils.find_prepared_file("travel_times", required=False) is not None


PAGES = ["Home", "Dataset Overview", "Travel-Time Prediction", "Route Optimization", "Route Map",
         "Baseline Comparison", "Model Evaluation", "Performance Analytics", "About"]
page = st.sidebar.radio("Navigation", PAGES)
st.sidebar.markdown("---")
st.sidebar.caption("Data folder:\n`" + str(config.PREPARED_DIR) + "`\n\nChange with the PREPARED_DIR environment variable.")

routes, routes_err = try_load(get_routes)
stops, stops_err = try_load(get_stops)
split_df = try_load(get_split)[0] if routes is not None else None


# ============================================================================== HOME
if page == "Home":
    st.title("🚚 AI-Based Intelligent Delivery Route Optimization System")
    st.write("A Deep Neural Network predicts travel times between delivery stops; Google OR-Tools uses those "
             "predictions to build efficient delivery routes, which are compared with Nearest Neighbor and "
             "Clarke-Wright Savings. Dataset: Amazon Last Mile Routing Research Challenge.")
    c = st.columns(4)
    kpi(c[0], "Delivery routes", f"{len(routes):,}" if routes is not None else "not loaded")
    n_stops = int((stops["type"] != "Station").sum()) if stops is not None else None
    kpi(c[1], "Delivery stops", f"{n_stops:,}" if n_stops is not None else "not loaded")
    pk = None
    if routes is not None and "n_packages" in routes:
        pk = routes["n_packages"].sum()
    elif stops is not None and "n_packages" in stops:
        pk = stops["n_packages"].sum()
    kpi(c[2], "Packages", f"{int(pk):,}" if pk is not None else "not available")
    metrics = ev.load_saved_metrics()
    sec = metrics.get("seconds") if metrics else None
    kpi(c[3], "DNN test MAE (s)", f"{sec['MAE']:.1f}" if sec else "not trained", "gray" if not sec else "green")
    st.write("")
    c = st.columns(3)
    kpi(c[0], "DNN model", "trained" if config.MODEL_PATH.exists() else "not trained", "green" if config.MODEL_PATH.exists() else "gray")
    runs = pd.read_csv(config.COMPARISON_LOG) if config.COMPARISON_LOG.exists() else None
    kpi(c[1], "Optimization runs logged", len(runs) // 3 if runs is not None else 0)
    kpi(c[2], "Actual travel-time file", "connected" if actual_available() else "missing", "green" if actual_available() else "gray")
    for msg in (routes_err, stops_err):
        if msg:
            st.warning(msg)
    if sec:
        st.subheader("DNN test metrics (seconds)")
        st.write(f"MAE **{sec['MAE']:.2f}**, RMSE **{sec['RMSE']:.2f}**, R² **{sec['R2']:.4f}** on {sec['n_samples']:,} held-out pairs.")
    else:
        st.info("The DNN has not been trained yet. Provide dnn_train/validation/test CSVs + dnn_scaling_metadata.json "
                "in the data folder, then run `python -m src.train_model`.")

# ============================================================================== DATASET OVERVIEW
elif page == "Dataset Overview":
    st.title("Dataset Overview")
    if routes is None or stops is None:
        st.error(routes_err or stops_err)
        st.stop()
    tab1, tab2, tab3 = st.tabs(["Tables", "Distributions", "Missing values"])
    with tab1:
        st.subheader("Routes"); st.dataframe(routes.head(500), width="stretch")
        st.subheader("Stops (first 1,000 rows)"); st.dataframe(stops.head(1000), width="stretch")
        st.caption(f"{len(routes):,} routes, {len(stops):,} stop rows (includes one depot row per route).")
    with tab2:
        cust = stops[stops["type"] != "Station"]
        c1, c2 = st.columns(2)
        per_route = cust.groupby("route_id").size()
        c1.plotly_chart(viz.hist_fig(per_route, "Delivery stops per route", "Stops"), width="stretch")
        if "n_packages" in cust:
            c2.plotly_chart(viz.hist_fig(cust.groupby("route_id")["n_packages"].sum(), "Packages per route", "Packages"), width="stretch")
        c1, c2 = st.columns(2)
        c1.plotly_chart(viz.bar_counts_fig(stops["type"].value_counts(), "Stop-type distribution"), width="stretch")
        if "stop_service_time_s" in cust:
            c2.plotly_chart(viz.hist_fig(cust["stop_service_time_s"], "Service time per stop (s)", "Seconds", log_y=True), width="stretch")
        if "stop_volume_cm3" in cust:
            st.plotly_chart(viz.hist_fig(cust["stop_volume_cm3"], "Stop volume demand (cm³)", "cm³", log_y=True), width="stretch")
        if "has_time_window" in cust:
            share = float(cust["has_time_window"].astype(float).mean())
            st.write(f"**Time-window statistics:** {share:.1%} of delivery stops carry a time window.")
        if "route_score" in routes:
            st.plotly_chart(viz.bar_counts_fig(routes["route_score"].value_counts(), "Route score classes (Amazon quality label - not travel time)"), width="stretch")
    with tab3:
        mv = pd.DataFrame({"routes_missing": routes.isna().sum(), }).join(pd.DataFrame({"stops_missing": stops.isna().sum()}), how="outer").fillna(0).astype(int)
        st.dataframe(mv[(mv.routes_missing > 0) | (mv.stops_missing > 0)] if (mv.sum().sum() > 0) else mv.head(0))
        if mv.sum().sum() == 0:
            st.success("No missing values in the loaded routes/stops tables.")

# ============================================================================== PREDICTION
elif page == "Travel-Time Prediction":
    st.title("Travel-Time Prediction (DNN)")
    if not model_available():
        st.warning("No trained model yet. Needed: `models/travel_time_dnn.keras` (created by `python -m src.train_model`) "
                   "and `dnn_scaling_metadata.json` in the data folder.")
        st.stop()
    if routes is None or stops is None:
        st.error(routes_err or stops_err); st.stop()
    rid = st.selectbox("Route", routes["route_id"].tolist())
    try:
        inst = dl.build_instance(rid, stops, routes)
    except Exception as e:
        friendly_error(e, "Loading route"); st.stop()
    labels = [("DEPOT " if i == 0 else f"#{i} ") + inst.node_ids[i] for i in range(inst.n)]
    c1, c2 = st.columns(2)
    o = c1.selectbox("Origin", range(inst.n), format_func=lambda i: labels[i], index=0)
    d = c2.selectbox("Destination", range(inst.n), format_func=lambda i: labels[i], index=min(1, inst.n - 1))
    compare_actual = st.checkbox("Also look up the actual travel time (scans travel_times_pairs.csv once per route; slow the first time)", value=False, disabled=not actual_available())
    if st.button("Predict travel time", type="primary"):
        try:
            if o == d:
                st.info("Origin and destination are the same stop: travel time is 0 s.")
            else:
                pred = get_predictor().predict_pair(inst, o, d)
                km = utils.haversine_m(inst.lat[o], inst.lng[o], inst.lat[d], inst.lng[d]) / 1000
                c = st.columns(3)
                kpi(c[0], "Predicted travel time", fmt_seconds(pred)); kpi(c[1], "Predicted seconds", f"{pred:,.0f}")
                kpi(c[2], "Straight-line distance (km)", f"{km:.2f}", "gray")
                if compare_actual:
                    with st.spinner("Scanning travel-time file..."):
                        act = dl.load_actual_matrix(inst).matrix[o, d]
                    st.write(f"**Actual:** {fmt_seconds(act)} ({act:,} s) | **Absolute error:** {abs(pred - act):,.0f} s")
        except Exception as e:
            friendly_error(e, "Prediction")

# ============================================================================== OPTIMIZATION
elif page == "Route Optimization":
    st.title("Intelligent Route Optimization")
    if routes is None or stops is None:
        st.error(routes_err or stops_err); st.stop()
    ids = routes["route_id"].tolist()
    if split_df is not None:
        sp = st.selectbox("Route subset", ["all"] + sorted(split_df["split"].unique().tolist()))
        if sp != "all":
            keep = set(split_df[split_df["split"] == sp]["route_id"].astype(str)); ids = [r for r in ids if r in keep]
    rid = st.selectbox("Route / scenario", ids)
    try:
        inst = dl.build_instance(rid, stops, routes)
    except Exception as e:
        friendly_error(e, "Loading route"); st.stop()
    c = st.columns(4)
    kpi(c[0], "Delivery stops", inst.n_customers)
    kpi(c[1], "Vehicle capacity (cm³)", f"{inst.capacity:,}" if inst.capacity else "n/a", "gray")
    kpi(c[2], "Total demand (cm³)", f"{int(inst.demand.sum()):,}" if inst.demand is not None else "n/a", "gray")
    kpi(c[3], "Stops with time windows", sum(t is not None for t in inst.tw) if inst.tw else 0, "gray")
    for n in inst.notes:
        st.caption("ℹ️ " + n)
    st.subheader("Settings")
    sources = {"haversine": pipeline.COST_SOURCES["haversine"]}
    if model_available():
        sources["dnn"] = pipeline.COST_SOURCES["dnn"]
    if actual_available():
        sources["actual"] = pipeline.COST_SOURCES["actual"]
    src_key = st.radio("Cost matrix", list(sources), format_func=lambda k: sources[k], horizontal=False)
    if "dnn" not in sources:
        st.caption("DNN costs unavailable until the model is trained.")
    eval_actual = st.checkbox("Score the routes with ACTUAL travel times (fair test of DNN-planned routes)",
                              value=False, disabled=not (src_key == "dnn" and "actual" in sources))
    algos = st.multiselect("Algorithms", pipeline.ALGORITHMS, default=pipeline.ALGORITHMS)
    c1, c2, c3 = st.columns(3)
    maxv = c1.number_input("Max vehicles (assumption, not a dataset value)", 1, 20, config.DEFAULT_MAX_VEHICLES)
    tl = c2.slider("OR-Tools time limit (s)", 1, 120, config.DEFAULT_SOLVER_TIME_LIMIT_S)
    twm = c3.selectbox("Time-window mode", ["soft", "hard"], disabled=not inst.has_tw)
    if src_key == "haversine":
        st.warning("Straight-line costs are in metres and are NOT road distances; time windows/service times are not simulated in this mode.")
    if st.button("Optimize route", type="primary", disabled=not algos):
        try:
            with st.spinner("Building cost matrix and optimizing..."):
                pred = get_predictor() if src_key == "dnn" else None
                plan = pipeline.get_cost_matrix(inst, src_key, pred)
                evm = pipeline.get_cost_matrix(inst, "actual") if eval_actual else None
                sols = pipeline.run_algorithms(inst, plan, algos, int(maxv), int(tl), twm, evm)
                pipeline.log_run(inst, src_key, "actual" if eval_actual else src_key, sols, int(maxv))
            st.session_state["last_run"] = {"inst": inst, "sols": sols, "source": src_key, "eval": "actual" if eval_actual else src_key, "label": plan.label}
        except Exception as e:
            friendly_error(e, "Optimization")
    lr = st.session_state.get("last_run")
    if lr and lr["inst"].route_id == inst.route_id:
        sols = lr["sols"]
        st.success(f"Results for route …{inst.route_id[-8:]} | planned with: {lr['label']} | scored with: {lr['eval']}")
        tbl = pipeline.solutions_to_table(sols)
        st.dataframe(tbl, width="stretch")
        pick = st.selectbox("Show delivery sequence for", list(sols))
        s = sols[pick]
        if s.metrics["violations"]:
            st.warning("Constraint violations: " + "; ".join(s.metrics["violations"]))
        else:
            st.success("All stops served; no constraint violations.")
        st.dataframe(pd.DataFrame(s.metrics["vehicle_summaries"]), width="stretch")
        seq = pipeline.sequence_table(inst, s)
        st.dataframe(seq, width="stretch", height=320)
        st.download_button("Download sequence (CSV)", seq.to_csv(index=False), f"sequence_{pick}_{inst.route_id[-8:]}.csv", "text/csv")

# ============================================================================== MAP
elif page == "Route Map":
    st.title("Interactive Route Map")
    lr = st.session_state.get("last_run")
    if not lr:
        st.info("Run an optimization first (Route Optimization page). The map then shows the depot, stops and routes.")
        st.stop()
    from streamlit_folium import st_folium
    names = st.multiselect("Algorithms to draw (toggle layers on the map too)", list(lr["sols"]), default=list(lr["sols"]))
    if names:
        m = viz.build_route_map(lr["inst"], lr["sols"], names)
        st_folium(m, height=620, use_container_width=True, returned_objects=[])
        st.caption("Coordinates are the real stop locations. Lines connect stops in visiting order (straight segments, not road geometry). "
                   "Black marker = depot. Colours: one per algorithm (or per vehicle when a single algorithm is shown).")

# ============================================================================== COMPARISON
elif page == "Baseline Comparison":
    st.title("Baseline Algorithm Comparison")
    lr = st.session_state.get("last_run")
    if not lr:
        st.info("Run an optimization with two or more algorithms first (Route Optimization page).")
        st.stop()
    t = pipeline.solutions_to_table(lr["sols"])
    st.dataframe(t, width="stretch")
    unit = "seconds" if t["cost_unit"].iloc[0] == "seconds" else "metres"
    c1, c2 = st.columns(2)
    c1.plotly_chart(viz.comparison_bar_fig(t, "total_travel_cost", f"Total travel cost ({unit})", unit), width="stretch")
    c2.plotly_chart(viz.comparison_bar_fig(t, "runtime_s", "Computation time (s)", "seconds"), width="stretch")
    if "OR-Tools" in lr["sols"] and len(lr["sols"]) > 1:
        ort = t.loc[t.algorithm == "OR-Tools", "total_travel_cost"].iloc[0]
        rows = [{"baseline": r.algorithm, "baseline cost": r.total_travel_cost, "OR-Tools cost": ort,
                 "improvement %": pipeline.improvement_pct(r.total_travel_cost, ort)} for r in t.itertuples() if r.algorithm != "OR-Tools"]
        st.subheader("OR-Tools improvement over baselines (this route; negative = OR-Tools worse)")
        st.dataframe(pd.DataFrame(rows).round(2), width="stretch")

# ============================================================================== MODEL EVAL
elif page == "Model Evaluation":
    st.title("DNN Model Evaluation")
    hist, metrics = ev.load_saved_history(), ev.load_saved_metrics()
    if not hist and not metrics:
        st.warning("No training results found. Train first: `python -m src.train_model` (needs prepared DNN files).")
        st.stop()
    if config.TRAIN_CONFIG_PATH.exists():
        cfg = json.loads(config.TRAIN_CONFIG_PATH.read_text())
        st.caption(f"Epochs run: {cfg['epochs_run']} | batch size {cfg['batch_size']} | seed {cfg['seed']} | features: {len(cfg['features'])} | train/val rows: {cfg['n_train']:,}/{cfg['n_val']:,}")
    if hist:
        st.plotly_chart(viz.training_loss_fig(hist), width="stretch")
    if metrics:
        sec = metrics.get("seconds")
        if sec:
            c = st.columns(4)
            kpi(c[0], "MAE (s)", f"{sec['MAE']:.2f}"); kpi(c[1], "RMSE (s)", f"{sec['RMSE']:.2f}")
            kpi(c[2], "MSE", f"{sec['MSE']:.1f}", "gray"); kpi(c[3], "R²", f"{sec['R2']:.4f}", "green")
        else:
            st.warning(metrics.get("note", "Metrics in seconds unavailable.")); st.json(metrics["scaled_units"])
        if config.PREDICTIONS_PATH.exists():
            dfp = pd.read_csv(config.PREDICTIONS_PATH)
            st.plotly_chart(viz.actual_vs_predicted_fig(dfp), width="stretch")
            c1, c2 = st.columns(2)
            if sec: c1.plotly_chart(viz.metrics_bar_fig(sec), width="stretch")
            c2.plotly_chart(viz.error_hist_fig(dfp), width="stretch")
            st.dataframe(dfp.head(200), width="stretch")
            st.download_button("Download prediction comparison (CSV)", dfp.to_csv(index=False), "dnn_test_predictions.csv", "text/csv")

# ============================================================================== ANALYTICS
elif page == "Performance Analytics":
    st.title("Performance Analytics (all logged runs)")
    with st.expander("Run a batch experiment now"):
        if routes is None:
            st.error(routes_err)
        else:
            c1, c2, c3 = st.columns(3)
            nr = c1.number_input("Number of routes", 1, 50, 5)
            src = c2.selectbox("Cost matrix", ["haversine"] + (["dnn"] if model_available() else []) + (["actual"] if actual_available() else []))
            tl = c3.slider("OR-Tools time limit per route (s)", 1, 30, 5)
            if st.button("Run batch", type="primary"):
                try:
                    rng = np.random.default_rng(config.RANDOM_SEED)
                    ids = list(rng.choice(routes["route_id"].tolist(), int(nr), replace=False))
                    bar = st.progress(0.0)
                    pred = get_predictor() if src == "dnn" else None
                    for k, rid in enumerate(ids, 1):
                        inst = dl.build_instance(rid, stops, routes)
                        plan = pipeline.get_cost_matrix(inst, src, pred)
                        sols = pipeline.run_algorithms(inst, plan, pipeline.ALGORITHMS, config.DEFAULT_MAX_VEHICLES, int(tl))
                        pipeline.log_run(inst, src, src, sols, config.DEFAULT_MAX_VEHICLES)
                        bar.progress(k / len(ids))
                    st.success("Batch finished.")
                except Exception as e:
                    friendly_error(e, "Batch experiment")
    if not config.COMPARISON_LOG.exists():
        st.info("No runs logged yet. Optimize a route or run a batch above."); st.stop()
    runs = pd.read_csv(config.COMPARISON_LOG)
    combo = st.selectbox("Cost matrix / scoring combination", sorted((runs.plan_source + " -> " + runs.eval_source).unique()))
    p, e = combo.split(" -> ")
    sub = runs[(runs.plan_source == p) & (runs.eval_source == e)]
    unit = sub.cost_unit.iloc[0]
    n_routes = sub.route_id.nunique()
    st.caption(f"{n_routes} routes, cost unit: {unit}. Averages are over routes that were run with all three algorithms.")
    agg = sub.groupby("algorithm").agg(mean_cost=("total_travel_cost", "mean"), mean_runtime_s=("runtime_s", "mean"),
                                       mean_vehicles=("n_vehicles", "mean"), violations=("n_violations", "sum"),
                                       feasible_share=("feasible", "mean")).reset_index()
    st.dataframe(agg.round(3), width="stretch")
    c1, c2 = st.columns(2)
    c1.plotly_chart(viz.comparison_bar_fig(agg, "mean_cost", f"Mean total cost ({unit})", unit), width="stretch")
    c2.plotly_chart(viz.comparison_bar_fig(agg, "mean_runtime_s", "Mean computation time (s)", "seconds"), width="stretch")
    piv = sub.pivot_table(index="route_id", columns="algorithm", values="total_travel_cost", aggfunc="last").dropna()
    if "OR-Tools" in piv and len(piv):
        out = []
        for b in [c for c in piv.columns if c != "OR-Tools"]:
            imp = 100 * (piv[b] - piv["OR-Tools"]) / piv[b]
            out.append({"baseline": b, "routes": len(piv), "mean improvement %": imp.mean(), "median %": imp.median(),
                        "routes where OR-Tools is better": int((piv["OR-Tools"] < piv[b]).sum())})
        st.subheader("OR-Tools improvement over baselines")
        st.dataframe(pd.DataFrame(out).round(2), width="stretch")
    st.download_button("Download all logged runs (CSV)", runs.to_csv(index=False), "comparison_runs.csv", "text/csv")

# ============================================================================== ABOUT
else:
    st.title("About the Project")
    st.markdown("""
**Problem.** Last-mile delivery is the most expensive part of logistics. Classical routing assumes fixed, geometric costs and ignores learned travel behaviour.

**Objectives.** (1) Predict travel time between stops with a DNN. (2) Optimise routes with Google OR-Tools using the predicted
directed travel-time matrix. (3) Compare with Nearest Neighbor and Clarke-Wright Savings. (4) Present everything in an interactive dashboard.

**Methodology.** Prepared Amazon Last Mile data → DNN (128-64-32, BatchNorm, Dropout 0.2, Adam, MSE) → directed cost matrix for one route →
OR-Tools CVRP(TW) / baselines → one shared evaluator (cost, vehicles, violations, runtime).

**Technology.** Python, TensorFlow/Keras, OR-Tools, Pandas/NumPy, Plotly, Folium, Streamlit.

**Honest limitations.** Vehicle count is a configurable assumption (one vehicle per Amazon route by default). Straight-line costs are a labelled fallback, not road distance.
Delivery priorities do not exist in the dataset and are not modelled. Time windows are used only if `stop_time_windows.csv` is supplied.
""")

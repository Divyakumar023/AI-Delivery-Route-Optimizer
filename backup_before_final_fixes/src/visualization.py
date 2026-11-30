"""Reusable Plotly charts and the Folium route map. Every function takes REAL data as input."""
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.route_utils import RoutingInstance, Solution

PALETTE = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2", "#ca8a04", "#db2777"]
ALGO_COLORS = {"Nearest Neighbor": "#f59e0b", "Clarke-Wright Savings": "#8b5cf6", "OR-Tools": "#10b981"}


def _layout(fig, title, h=380):
    fig.update_layout(title=title, height=h, margin=dict(l=10, r=10, t=50, b=10), template="plotly_white")
    return fig


def training_loss_fig(history: Dict) -> go.Figure:
    fig = go.Figure()
    ep = list(range(1, len(history["loss"]) + 1))
    fig.add_scatter(x=ep, y=history["loss"], name="Training loss (MSE, scaled)", mode="lines")
    if "val_loss" in history:
        fig.add_scatter(x=ep, y=history["val_loss"], name="Validation loss (MSE, scaled)", mode="lines")
    fig.update_xaxes(title="Epoch"); fig.update_yaxes(title="Loss")
    return _layout(fig, "Training vs validation loss")


def actual_vs_predicted_fig(df: pd.DataFrame, max_points: int = 5000) -> go.Figure:
    d = df.sample(min(len(df), max_points), random_state=42)
    fig = px.scatter(d, x="actual_s", y="predicted_s", opacity=0.35, labels={"actual_s": "Actual (s)", "predicted_s": "Predicted (s)"})
    lim = float(max(d.actual_s.max(), d.predicted_s.max()))
    fig.add_scatter(x=[0, lim], y=[0, lim], mode="lines", name="Perfect prediction", line=dict(dash="dash", color="red"))
    return _layout(fig, f"Actual vs predicted travel time (test set, {len(d)} sampled points)", 460)


def error_hist_fig(df: pd.DataFrame) -> go.Figure:
    fig = px.histogram((df.predicted_s - df.actual_s), nbins=60, labels={"value": "Prediction error (s)"})
    fig.update_layout(showlegend=False)
    return _layout(fig, "Prediction error distribution (test set)")


def metrics_bar_fig(m: Dict[str, float]) -> go.Figure:
    fig = px.bar(x=["MAE (s)", "RMSE (s)"], y=[m["MAE"], m["RMSE"]], color=["MAE (s)", "RMSE (s)"])
    fig.update_layout(showlegend=False)
    return _layout(fig, "MAE vs RMSE (seconds, test set)", 320)


def comparison_bar_fig(df: pd.DataFrame, value_col: str, title: str, ylabel: str) -> go.Figure:
    fig = px.bar(df, x="algorithm", y=value_col, color="algorithm", color_discrete_map=ALGO_COLORS,
                 labels={value_col: ylabel, "algorithm": ""}, text_auto=".3s")
    fig.update_layout(showlegend=False)
    return _layout(fig, title, 340)


def hist_fig(series: pd.Series, title: str, xlabel: str, nbins: int = 50, log_y: bool = False) -> go.Figure:
    fig = px.histogram(series.dropna(), nbins=nbins, labels={"value": xlabel}, log_y=log_y)
    fig.update_layout(showlegend=False)
    return _layout(fig, title, 320)


def bar_counts_fig(counts: pd.Series, title: str) -> go.Figure:
    fig = px.bar(x=counts.index.astype(str), y=counts.values, labels={"x": "", "y": "Count"})
    return _layout(fig, title, 320)


def build_route_map(inst: RoutingInstance, solutions: Dict[str, Solution], show: Optional[List[str]] = None):
    """Folium map: depot, numbered stops and one coloured polyline per vehicle route.
    Lines join stops in visiting order (straight segments, NOT road geometry)."""
    import folium
    m = folium.Map(location=[float(inst.lat[0]), float(inst.lng[0])], zoom_start=12, tiles="OpenStreetMap")
    folium.Marker([float(inst.lat[0]), float(inst.lng[0])], tooltip=f"Depot ({inst.station_code or 'Station'})",
                  icon=folium.Icon(color="black", icon="home", prefix="fa")).add_to(m)
    names = show or list(solutions)
    for a_idx, name in enumerate(names):
        sol = solutions[name]
        grp = folium.FeatureGroup(name=name, show=(a_idx == len(names) - 1))
        for v, r in enumerate(sol.routes):
            col = PALETTE[(v + a_idx * 3) % len(PALETTE)] if len(names) == 1 else ALGO_COLORS.get(name, PALETTE[a_idx])
            if len(sol.routes) > 1 and len(names) > 1:
                col = PALETTE[v % len(PALETTE)]
            pts = [[float(inst.lat[0]), float(inst.lng[0])]] + [[float(inst.lat[n]), float(inst.lng[n])] for n in r] \
                + [[float(inst.lat[0]), float(inst.lng[0])]]
            folium.PolyLine(pts, color=col, weight=3, opacity=0.8, tooltip=f"{name} - vehicle {v + 1}").add_to(grp)
            for order, n in enumerate(r, 1):
                tip = f"{name} v{v + 1} stop #{order} (id {inst.node_ids[n]})"
                if inst.demand is not None:
                    tip += f" | volume {int(inst.demand[n])} cm3"
                if inst.tw is not None and inst.tw[n]:
                    tip += f" | window {inst.tw[n][0]:.0f}-{inst.tw[n][1]:.0f}s"
                folium.CircleMarker([float(inst.lat[n]), float(inst.lng[n])], radius=4, color=col, fill=True,
                                    fill_opacity=0.9, tooltip=tip,
                                    popup=folium.Popup(f"<b>{name}</b><br>vehicle {v + 1}, stop #{order}<br>id {inst.node_ids[n]}", max_width=220)).add_to(grp)
                if len(names) == 1 and len(r) <= 60:
                    folium.Marker([float(inst.lat[n]), float(inst.lng[n])], icon=folium.DivIcon(
                        html=f'<div style="font-size:9px;color:#fff;background:{col};border-radius:8px;width:16px;height:16px;'
                             f'text-align:center;line-height:16px;transform:translate(-8px,-8px)">{order}</div>')).add_to(grp)
        grp.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    return m

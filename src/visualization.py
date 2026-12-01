"""Reusable Plotly charts and the Folium route map. Every function takes REAL data as input."""
import html
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests

from src.route_utils import RoutingInstance, Solution

PALETTE = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2", "#ca8a04", "#db2777"]
ALGO_COLORS = {"Nearest Neighbor": "#f59e0b", "Clarke-Wright Savings": "#8b5cf6", "OR-Tools": "#10b981"}
OSRM_ROUTING_URL = "https://router.project-osrm.org/route/v1/driving"
MAX_OSRM_COORDINATES = 80
ALTERNATIVE_ROUTE_COLORS = ["#7c3aed", "#0891b2", "#ea580c"]


class RoadRoutingError(RuntimeError):
    pass


@dataclass(frozen=True)
class RoadRouteOption:
    label: str
    geometry: tuple[tuple[float, float], ...]
    distance_m: float
    duration_s: Optional[float]


@dataclass(frozen=True)
class RouteMapLegChoice:
    vehicle_index: int
    leg_index: int
    origin: int
    destination: int
    label: str


def _request_osrm(
    coordinates: tuple[tuple[float, float], ...],
    alternatives: bool = False,
) -> dict:
    if len(coordinates) < 2:
        raise RoadRoutingError("A road route requires at least two stops.")
    for lat, lon in coordinates:
        if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
            raise RoadRoutingError("A stop has invalid latitude or longitude.")

    encoded = ";".join(f"{lon:.7f},{lat:.7f}" for lat, lon in coordinates)
    params = {"overview": "false", "steps": "true", "geometries": "geojson"}
    if alternatives:
        params["alternatives"] = "true"
    try:
        response = requests.get(
            f"{OSRM_ROUTING_URL}/{encoded}",
            params=params,
            timeout=(4, 15),
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RoadRoutingError(f"Could not retrieve road directions from OSRM: {exc}") from exc

    try:
        data = response.json()
    except ValueError as exc:
        raise RoadRoutingError("OSRM returned an invalid response.") from exc
    if not isinstance(data, dict) or data.get("code") != "Ok":
        detail = data.get("message", "No drivable route was found.") if isinstance(data, dict) else "Invalid response."
        raise RoadRoutingError(f"OSRM could not route this segment: {detail}")
    return data


def _parse_osrm_leg(
    leg: dict,
    start: tuple[float, float],
    end: tuple[float, float],
    allow_coincident_empty: bool = False,
) -> tuple[tuple[tuple[float, float], ...], float, Optional[float]]:
    distance_m = leg.get("distance")
    if not isinstance(distance_m, (int, float)) or not math.isfinite(distance_m) or distance_m < 0:
        raise RoadRoutingError("OSRM returned an invalid road distance.")
    duration_s = leg.get("duration")
    if not isinstance(duration_s, (int, float)) or not math.isfinite(duration_s) or duration_s < 0:
        duration_s = None

    steps = leg.get("steps")
    if not isinstance(steps, list):
        raise RoadRoutingError("OSRM returned incomplete road geometry.")
    points = []
    for step in steps:
        geometry = step.get("geometry") if isinstance(step, dict) else None
        coordinates = geometry.get("coordinates") if isinstance(geometry, dict) else None
        if not isinstance(coordinates, list):
            raise RoadRoutingError("OSRM returned incomplete road geometry.")
        for coordinate in coordinates:
            if not isinstance(coordinate, (list, tuple)) or len(coordinate) < 2:
                raise RoadRoutingError("OSRM returned invalid road geometry.")
            try:
                lon, lat = float(coordinate[0]), float(coordinate[1])
            except (TypeError, ValueError) as exc:
                raise RoadRoutingError("OSRM returned invalid road geometry.") from exc
            if not math.isfinite(lat) or not math.isfinite(lon):
                raise RoadRoutingError("OSRM returned invalid road geometry.")
            point = (lat, lon)
            if not points or point != points[-1]:
                points.append(point)
    if len(points) < 2:
        same_location = round(start[0], 7) == round(end[0], 7) and round(start[1], 7) == round(end[1], 7)
        if allow_coincident_empty and distance_m == 0 and same_location:
            return (), float(distance_m), float(duration_s) if duration_s is not None else None
        raise RoadRoutingError("OSRM returned incomplete geometry for a stop-to-stop leg.")
    return tuple(points), float(distance_m), float(duration_s) if duration_s is not None else None


@lru_cache(maxsize=128)
def _road_legs(coordinates: tuple[tuple[float, float], ...]) -> tuple:
    if len(coordinates) < 2:
        return ()

    road_legs = []
    chunk_step = MAX_OSRM_COORDINATES - 1
    for start in range(0, len(coordinates) - 1, chunk_step):
        chunk = coordinates[start:start + MAX_OSRM_COORDINATES]
        data = _request_osrm(chunk)
        routes = data.get("routes")
        if not isinstance(routes, list) or not routes or not isinstance(routes[0], dict):
            raise RoadRoutingError("OSRM returned no route geometry.")
        legs = routes[0].get("legs")
        if not isinstance(legs, list) or len(legs) != len(chunk) - 1:
            raise RoadRoutingError("OSRM returned incomplete stop-to-stop route data.")

        for leg_index, leg in enumerate(legs):
            points, distance_m, _ = _parse_osrm_leg(
                leg,
                chunk[leg_index],
                chunk[leg_index + 1],
                allow_coincident_empty=True,
            )
            road_legs.append((points, distance_m))

    return tuple(road_legs)


@lru_cache(maxsize=256)
def _road_route_options(coordinates: tuple[tuple[float, float], ...]) -> tuple[RoadRouteOption, ...]:
    if len(coordinates) != 2:
        raise RoadRoutingError("Alternative routes are requested for exactly one stop-to-stop leg.")
    data = _request_osrm(coordinates, alternatives=True)
    routes = data.get("routes")
    if not isinstance(routes, list) or not routes:
        raise RoadRoutingError("OSRM returned no valid road route for this leg.")

    options = []
    for index, route in enumerate(routes):
        if not isinstance(route, dict):
            raise RoadRoutingError("OSRM returned invalid route data.")
        legs = route.get("legs")
        if not isinstance(legs, list) or len(legs) != 1 or not isinstance(legs[0], dict):
            raise RoadRoutingError("OSRM returned incomplete route data for this leg.")
        geometry, distance_m, duration_s = _parse_osrm_leg(
            legs[0], coordinates[0], coordinates[1]
        )
        label = "Main route (OSRM primary)" if index == 0 else f"Alternative road route {index}"
        options.append(RoadRouteOption(label, geometry, distance_m, duration_s))
    return tuple(options)


def route_map_leg_choices(inst: RoutingInstance, solution: Solution) -> list[RouteMapLegChoice]:
    choices = []
    for vehicle_index, route in enumerate(solution.routes):
        if not route:
            continue
        sequence = [0] + route + [0]
        for leg_index, (origin, destination) in enumerate(zip(sequence, sequence[1:])):
            origin_label = "Depot" if origin == 0 else f"Stop {inst.node_ids[origin]}"
            destination_label = "Depot" if destination == 0 else f"Stop {inst.node_ids[destination]}"
            choices.append(RouteMapLegChoice(
                vehicle_index,
                leg_index,
                origin,
                destination,
                f"Vehicle {vehicle_index + 1}: {origin_label} → {destination_label}",
            ))
    return choices


def get_road_route_options(
    inst: RoutingInstance,
    origin: int,
    destination: int,
) -> tuple[RoadRouteOption, ...]:
    coordinates = (
        (float(inst.lat[origin]), float(inst.lng[origin])),
        (float(inst.lat[destination]), float(inst.lng[destination])),
    )
    return _road_route_options(coordinates)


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


def build_route_map(
    inst: RoutingInstance,
    solutions: Dict[str, Solution],
    show: Optional[List[str]] = None,
    selected_leg: Optional[RouteMapLegChoice] = None,
    route_options: Optional[tuple[RoadRouteOption, ...]] = None,
    selected_option_index: int = 0,
):
    """Folium map with numbered stops and road-following paths with per-leg distances."""
    import folium
    if selected_leg is not None:
        if not route_options:
            raise RoadRoutingError("No road route options are available for the selected leg.")
        if not 0 <= selected_option_index < len(route_options):
            raise ValueError("The selected road route option is out of range.")
    m = folium.Map(
        location=[float(inst.lat[0]), float(inst.lng[0])],
        zoom_start=12,
        tiles="OpenStreetMap",
        control_scale=True,
    )
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri",
        name="Satellite",
    ).add_to(m)
    folium.Marker([float(inst.lat[0]), float(inst.lng[0])], tooltip=f"Depot ({inst.station_code or 'Station'})",
                  icon=folium.Icon(color="black", icon="home", prefix="fa")).add_to(m)
    names = show or list(solutions)
    map_points = [(float(inst.lat[0]), float(inst.lng[0]))]
    for a_idx, name in enumerate(names):
        sol = solutions[name]
        route_data = []
        total_road_m = 0.0
        for vehicle_index, r in enumerate(sol.routes):
            sequence = [0] + r + [0]
            coords = tuple((float(inst.lat[n]), float(inst.lng[n])) for n in sequence)
            map_points.extend(coords)
            legs = _road_legs(coords) if r else ()
            for leg_index, (_, distance_m) in enumerate(legs):
                if selected_leg is not None and (
                    selected_leg.vehicle_index == vehicle_index and selected_leg.leg_index == leg_index
                ):
                    if route_options is None:
                        raise RoadRoutingError("No road route options are available for the selected leg.")
                    total_road_m += route_options[selected_option_index].distance_m
                else:
                    total_road_m += distance_m
            route_data.append((vehicle_index, r, sequence, legs))
        layer_name = f"{name} · {total_road_m / 1000:.1f} road km"
        grp = folium.FeatureGroup(name=layer_name, show=(a_idx == len(names) - 1))
        for v, r, sequence, legs in route_data:
            if len(sol.routes) > 1:
                col = PALETTE[v % len(PALETTE)]
            else:
                col = ALGO_COLORS.get(name, PALETTE[a_idx])
            for leg_index, (leg, origin, destination) in enumerate(zip(legs, sequence, sequence[1:])):
                points, distance_m = leg
                if not points:
                    continue
                if selected_leg is not None and (
                    selected_leg.vehicle_index == v and selected_leg.leg_index == leg_index
                ):
                    for option_index in [
                        i for i in range(len(route_options)) if i != selected_option_index
                    ] + [selected_option_index]:
                        option = route_options[option_index]
                        is_selected = option_index == selected_option_index
                        color_index = option_index if option_index < selected_option_index else option_index - 1
                        option_color = col if is_selected else ALTERNATIVE_ROUTE_COLORS[
                            color_index % len(ALTERNATIVE_ROUTE_COLORS)
                        ]
                        map_points.extend(option.geometry)
                        duration = (
                            f" · estimated {option.duration_s / 60:.0f} min"
                            if option.duration_s is not None else ""
                        )
                        tooltip = (
                            f"{html.escape(option.label)} · road distance {option.distance_m / 1000:.2f} km"
                            f"{duration}"
                        )
                        if is_selected:
                            folium.PolyLine(
                                option.geometry,
                                color="#ffffff",
                                weight=11,
                                opacity=0.95,
                            ).add_to(grp)
                        folium.PolyLine(
                            option.geometry,
                            color=option_color,
                            weight=7 if is_selected else 4,
                            opacity=1.0 if is_selected else 0.8,
                            dash_array=None if is_selected else "8, 6",
                            tooltip=tooltip,
                        ).add_to(grp)
                else:
                    tooltip = (
                        f"{html.escape(name)} · vehicle {v + 1} · "
                        f"{html.escape(str(inst.node_ids[origin]))} → "
                        f"{html.escape(str(inst.node_ids[destination]))} · "
                        f"road distance {distance_m / 1000:.2f} km"
                    )
                    map_points.extend(points)
                    folium.PolyLine(
                        points, color="#ffffff", weight=7, opacity=0.9
                    ).add_to(grp)
                    folium.PolyLine(
                        points, color=col, weight=4, opacity=0.9, tooltip=tooltip
                    ).add_to(grp)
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
            if selected_leg is not None and selected_leg.vehicle_index == v:
                if (
                    not 0 <= selected_leg.leg_index < len(sequence) - 1
                    or sequence[selected_leg.leg_index] != selected_leg.origin
                    or sequence[selected_leg.leg_index + 1] != selected_leg.destination
                ):
                    raise ValueError("The selected stop-to-stop leg is not part of this vehicle route.")
                for node, label, color, icon in (
                    (selected_leg.origin, "START", "green", "play"),
                    (selected_leg.destination, "DESTINATION", "red", "flag-checkered"),
                ):
                    folium.Marker(
                        [float(inst.lat[node]), float(inst.lng[node])],
                        tooltip=f"{label}: {html.escape(str(inst.node_ids[node]))}",
                        icon=folium.Icon(color=color, icon=icon, prefix="fa"),
                    ).add_to(grp)
        grp.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    if map_points:
        min_lat = min(point[0] for point in map_points)
        min_lng = min(point[1] for point in map_points)
        max_lat = max(point[0] for point in map_points)
        max_lng = max(point[1] for point in map_points)
        m.fit_bounds([[min_lat, min_lng], [max_lat, max_lng]], padding=[32, 32], max_zoom=14)
    return m

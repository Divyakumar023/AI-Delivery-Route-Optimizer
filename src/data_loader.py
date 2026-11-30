"""Safe loaders for the files produced by preprocessing.py.

KEY FIX: Amazon stop IDs include the literal code "NA". pandas treats "NA" as a
missing value by default, which silently turns 1,346 real stops into NaN.
We therefore read with keep_default_na=False and only treat '' as missing.
"""
import gzip
from pathlib import Path

import pandas as pd

import config


class DataFileMissing(FileNotFoundError):
    pass


def _require(path: Path) -> Path:
    if not Path(path).exists():
        raise DataFileMissing(f"Required file not found: {path}")
    return Path(path)


def load_routes(base: Path = None) -> pd.DataFrame:
    base = Path(base or config.PREPROCESSED_DIR)
    return pd.read_csv(_require(base / "cleaned_dataset.csv"))


def load_stops(base: Path = None) -> pd.DataFrame:
    base = Path(base or config.PREPROCESSED_DIR)
    df = pd.read_csv(_require(base / "cleaned_stops.csv.gz"),
                     keep_default_na=False, na_values=[""],
                     dtype={"route_id": "string", "stop_id": "string", "zone_id": "string"})
    return df


def load_split(base: Path = None) -> pd.DataFrame:
    base = Path(base or config.PREPROCESSED_DIR)
    return pd.read_csv(_require(base / "split_route_ids.csv"))


def get_route_instance(route_id: str, stops: pd.DataFrame) -> pd.DataFrame:
    """Return one route's stops (depot first). Raises ValueError for unknown IDs."""
    if stops is None or len(stops) == 0:
        raise ValueError("stops table is empty")
    sub = stops[stops["route_id"] == route_id]
    if sub.empty:
        raise ValueError(f"Unknown route_id: {route_id}")
    sub = sub.copy()
    sub["_is_depot"] = (sub["type"] == "Station").astype(int)
    return sub.sort_values("_is_depot", ascending=False).drop(columns="_is_depot").reset_index(drop=True)


# =====================================================================================
# Stage-3 additions: schema-tolerant loaders for the PREPARED files (config.FILE_CANDIDATES)
# No preprocessing happens here: columns are only renamed to standard names.
# =====================================================================================
import json
import time
from typing import List, Optional, Tuple

import numpy as np

from src import utils
from src.route_utils import RoutingInstance, CostMatrix


def _read_csv_safe(path: Path, **kw) -> pd.DataFrame:
    # keep_default_na=False protects stop code "NA"; only empty cells are missing
    return pd.read_csv(path, keep_default_na=False, na_values=[""], **kw)


def load_routes_std() -> pd.DataFrame:
    p = utils.find_prepared_file("routes")
    df = _read_csv_safe(p)
    df = utils.apply_aliases(df, config.ROUTE_ALIASES, ["route_id"], f"Routes file {p.name}")
    df["route_id"] = df["route_id"].astype(str)
    # The bundled route file records a UTC clock time rather than an explicit
    # numeric departure hour.  Derive the same feature without changing source
    # data, so the DNN feature builder and time-window conversion can use it.
    if "departure_hour" not in df.columns and "departure_time_utc" in df.columns:
        parsed = pd.to_datetime(df["departure_time_utc"], format="%H:%M:%S", errors="coerce")
        df["departure_hour"] = parsed.dt.hour + parsed.dt.minute / 60 + parsed.dt.second / 3600
    return df


def load_stops_std() -> pd.DataFrame:
    p = utils.find_prepared_file("stops")
    df = _read_csv_safe(p)
    df = utils.apply_aliases(df, config.STOP_ALIASES,
                             ["route_id", "stop_id", "type", "lat", "lng"], f"Stops file {p.name}")
    df["route_id"] = df["route_id"].astype(str)
    df["stop_id"] = df["stop_id"].astype(str)
    return df


def load_split_ids() -> Optional[pd.DataFrame]:
    p = utils.find_prepared_file("split_ids", required=False)
    return pd.read_csv(p) if p else None


def load_time_windows(route_id: str, departure: Optional[object] = None) -> Optional[pd.DataFrame]:
    """Time windows for ONE route (seconds since departure). None if the file is absent."""
    p = utils.find_prepared_file("time_windows", required=False)
    if p is None:
        return None
    df = _read_csv_safe(p)
    # The supplied preprocessing output stores absolute UTC datetimes rather
    # than seconds-from-departure.  Convert it when the route departure is
    # available; otherwise it is an optional constraint and is safely skipped.
    if {"window_start_utc", "window_end_utc"}.issubset(df.columns):
        if departure is None:
            return None
        start = pd.to_datetime(df["window_start_utc"], errors="coerce")
        end = pd.to_datetime(df["window_end_utc"], errors="coerce")
        depart = pd.to_datetime(departure, errors="coerce")
        if pd.isna(depart):
            return None
        df["tw_start_s"] = (start - depart).dt.total_seconds()
        df["tw_end_s"] = (end - depart).dt.total_seconds()
    df = utils.apply_aliases(df, config.TW_ALIASES, list(config.TW_ALIASES), f"Time-window file {p.name}")
    df["route_id"] = df["route_id"].astype(str)
    df["stop_id"] = df["stop_id"].astype(str)
    df = df[df["route_id"] == str(route_id)].copy()
    bounds = df[["tw_start_s", "tw_end_s"]].apply(pd.to_numeric, errors="raise")
    values = bounds.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise utils.MissingInputError(
            f"Time-window file {p.name} contains an infinite bound for route {route_id}.")
    df[["tw_start_s", "tw_end_s"]] = bounds
    df = df.dropna(subset=["tw_start_s", "tw_end_s"])
    reversed_window = df["tw_start_s"] > df["tw_end_s"]
    if reversed_window.any():
        bad_stops = df.loc[reversed_window, "stop_id"].head(5).tolist()
        raise utils.MissingInputError(
            f"Time-window file {p.name} has start times after end times for route {route_id}, "
            f"stop(s): {', '.join(bad_stops)}.")
    return df


def build_instance(route_id: str, stops: pd.DataFrame, routes: Optional[pd.DataFrame] = None,
                   use_time_windows: bool = True) -> RoutingInstance:
    """Create one routing scenario (depot = node 0). Missing optional data disables that
    constraint and records a note; nothing is invented."""
    route_id = str(route_id)
    sub = stops[stops["route_id"] == route_id]
    if sub.empty:
        raise ValueError(f"Unknown route_id: {route_id}")
    depot = sub[sub["type"] == "Station"]
    if len(depot) != 1:
        raise ValueError(f"Route {route_id} must have exactly one 'Station' (depot) row, found {len(depot)}")
    cust = sub[sub["type"] != "Station"]
    if len(cust) == 0:
        raise ValueError(f"Route {route_id} has no delivery stops")
    if len(cust) > config.MAX_STOPS_FOR_INTERACTIVE:
        raise ValueError(f"Route {route_id} has {len(cust)} stops (limit {config.MAX_STOPS_FOR_INTERACTIVE})")
    sub = pd.concat([depot, cust]).reset_index(drop=True)
    if sub[["lat", "lng"]].isna().any().any():
        raise ValueError(f"Route {route_id} has stops without coordinates")
    notes = []
    demand = capacity = service = None
    if "stop_volume_cm3" in sub and sub["stop_volume_cm3"].notna().all():
        demand = np.rint(sub["stop_volume_cm3"].to_numpy(dtype=float)).astype(np.int64)
        demand[0] = 0
    else:
        notes.append("No stop volume column -> capacity constraint not modelled.")
    r = None
    if routes is not None and "route_id" in routes.columns:
        rr = routes[routes["route_id"] == route_id]
        if len(rr):
            r = rr.iloc[0]
            if "executor_capacity_cm3" in r and pd.notna(r["executor_capacity_cm3"]):
                capacity = int(r["executor_capacity_cm3"])
    if capacity is None and demand is not None:
        demand = None
        notes.append("No vehicle capacity for this route -> capacity constraint not modelled.")
    if "stop_service_time_s" in sub and sub["stop_service_time_s"].notna().all():
        service = sub["stop_service_time_s"].to_numpy(dtype=float).copy()
        service[0] = 0.0
    else:
        notes.append("No service-time column -> service time not modelled.")
    tw = None
    if use_time_windows:
        departure = None
        if r is not None and "date_YYYY_MM_DD" in r and "departure_time_utc" in r:
            departure = f"{r['date_YYYY_MM_DD']} {r['departure_time_utc']}"
        twdf = load_time_windows(route_id, departure)
        if twdf is None:
            notes.append("stop_time_windows.csv not found -> time windows not modelled.")
        else:
            m = {row.stop_id: (float(row.tw_start_s), float(row.tw_end_s)) for row in twdf.itertuples()}
            tw = [m.get(s) if i > 0 else None for i, s in enumerate(sub["stop_id"])]
            if not any(t is not None for t in tw):
                tw = None
                notes.append("No time windows for this route's stops.")
    dep_hour = float(r["departure_hour"]) if r is not None and "departure_hour" in r and pd.notna(r["departure_hour"]) else None
    return RoutingInstance(
        route_id=route_id, node_ids=sub["stop_id"].tolist(), lat=sub["lat"].to_numpy(float),
        lng=sub["lng"].to_numpy(float), demand=demand, capacity=capacity, service_s=service, tw=tw,
        departure_hour=dep_hour, station_code=(str(r["station_code"]) if r is not None and "station_code" in r else None),
        types=sub["type"].tolist(),
        n_packages=sub["n_packages"].to_numpy(float) if "n_packages" in sub else None, notes=notes)


# ------------------------------------------------------------------ actual travel times
def _tt_columns(path: Path) -> dict:
    header = pd.read_csv(path, nrows=0).columns.tolist()
    out = {}
    for k, cands in config.TT_COLUMN_CANDIDATES.items():
        hit = next((c for c in cands if c in header), None)
        if hit is None:
            raise utils.MissingInputError(
                f"travel_times_pairs.csv has no '{k}' column (accepted: {', '.join(cands)}). Found: {header}")
        out[k] = hit
    return out


def load_actual_matrix(inst: RoutingInstance, use_cache: bool = True) -> CostMatrix:
    """Directed actual travel-time matrix for ONE route, read from the huge CSV in chunks
    (the 7.5 GB file is never loaded fully). The result is cached per route."""
    config.ensure_dirs()
    cache = config.CACHE_DIR / f"actual_{inst.route_id}.npy"
    if use_cache and cache.exists():
        return CostMatrix(np.load(cache), "seconds", "actual")
    p = utils.find_prepared_file("travel_times")
    cols = _tt_columns(p)
    idx = {s: i for i, s in enumerate(inst.node_ids)}
    mat = np.full((inst.n, inst.n), -1, dtype=np.int64)
    seen = False
    for chunk in pd.read_csv(p, usecols=list(cols.values()), chunksize=config.TT_CHUNK_ROWS,
                             keep_default_na=False, na_values=[""],
                             dtype={cols["route"]: "string", cols["origin"]: "string", cols["dest"]: "string"}):
        sel = chunk[chunk[cols["route"]] == inst.route_id]
        if sel.empty:
            if seen and config.TT_ASSUME_GROUPED:
                break
            continue
        seen = True
        o = sel[cols["origin"]].map(idx)
        d = sel[cols["dest"]].map(idx)
        ok = o.notna() & d.notna()
        mat[o[ok].astype(int).to_numpy(), d[ok].astype(int).to_numpy()] = \
            np.rint(sel.loc[ok, cols["time"]].astype(float).to_numpy()).astype(np.int64)
    if not seen:
        raise utils.MissingInputError(f"Route {inst.route_id} not found in {p.name}")
    np.fill_diagonal(mat, 0)
    if (mat < 0).any():
        raise utils.MissingInputError(
            f"Actual travel-time matrix for route {inst.route_id} is incomplete "
            f"({int((mat < 0).sum())} missing pairs in {p.name}).")
    np.save(cache, mat)
    return CostMatrix(mat, "seconds", "actual")


# ------------------------------------------------------------------ DNN splits + metadata
class MetadataError(ValueError):
    pass


def load_scaling_metadata() -> dict:
    p = utils.find_prepared_file("scaling_meta")
    return parse_scaling_metadata(json.loads(Path(p).read_text()))


def parse_scaling_metadata(raw: dict) -> dict:
    """SINGLE adapter point between ChatGPT's dnn_scaling_metadata.json and this project.

    Returns {'feature_columns', 'target_column', 'feature_mean', 'feature_scale',
             'target_mean', 'target_scale', 'target_scaled'}.
    Accepted spellings are listed below; edit only this function if your file differs."""
    def pick(d, *keys):
        for k in keys:
            if k in d and d[k] is not None:
                return d[k]
        return None

    feats = pick(raw, "feature_columns", "features", "input_columns")
    # Metadata made by prepare_dnn_features.py records the original numeric
    # fields plus categories, while its CSV contains the corresponding one-hot
    # columns.  Expand that format explicitly rather than guessing all numeric
    # CSV columns (which would accidentally include targets/identifiers).
    prepared_schema = feats is None and "numeric_features" in raw
    if prepared_schema:
        numeric = raw.get("numeric_features")
        category_maps = raw.get("category_maps", {})
        if not isinstance(numeric, list) or not isinstance(category_maps, dict):
            raise MetadataError("numeric_features must be a list and category_maps must be an object")
        feats = list(numeric)
        for column in raw.get("categorical_features", []):
            values = category_maps.get(column)
            if not isinstance(values, list):
                raise MetadataError(f"category_maps is missing values for '{column}'")
            feats.extend(f"{column}_{value}" for value in values)
    if isinstance(feats, dict):
        feats = list(feats)
    target = pick(raw, "target_column", "target", "target_name") or config.TARGET_COLUMN
    sc = pick(raw, "scaler", "feature_scaler", "scaling") or {}
    fmean = pick(sc, "mean", "means") or pick(raw, "feature_means", "numeric_means", "mean")
    fscale = pick(sc, "scale", "std", "stds") or pick(raw, "feature_stds", "feature_scales", "numeric_stds", "std", "scale")
    tsc = pick(raw, "target_scaler", "target_scaling") or {}
    tmean = pick(tsc, "mean") if tsc else pick(raw, "target_mean")
    tscale = pick(tsc, "scale", "std") if tsc else pick(raw, "target_std", "target_scale")
    target_scaled = pick(raw, "target_scaled")
    if target_scaled is None:
        target_scaled = tmean is not None and tscale is not None
    if isinstance(fmean, list) and feats:
        fmean = dict(zip(feats, fmean))
    if isinstance(fscale, list) and feats:
        fscale = dict(zip(feats, fscale))
    return {"feature_columns": feats, "target_column": target,
            "model_target_column": "travel_time_scaled" if prepared_schema and bool(target_scaled) else target,
            "feature_mean": fmean or {},
            "feature_scale": fscale or {}, "target_mean": tmean, "target_scale": tscale,
            "target_scaled": bool(target_scaled)}


def load_dnn_split(name: str, meta: Optional[dict] = None) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """name in {'train','val','test'} -> (X float32, y float32, feature_columns)."""
    keys = {"train": "dnn_train", "val": "dnn_val", "test": "dnn_test"}
    if name not in keys:
        raise ValueError("name must be one of: 'train', 'val', 'test'")
    key = keys[name]
    p = utils.find_prepared_file(key)
    meta = meta or load_scaling_metadata()
    df = pd.read_csv(p)
    target = meta.get("model_target_column", meta["target_column"])
    if target not in df.columns:
        raise utils.MissingInputError(f"{p.name} has no target column '{target}'.")
    feats = meta["feature_columns"] or [c for c in df.columns
                                        if c != target and c not in config.FORBIDDEN_FEATURES
                                        and pd.api.types.is_numeric_dtype(df[c])]
    bad = [c for c in feats if c in config.FORBIDDEN_FEATURES]
    if bad:
        raise MetadataError(f"Leakage guard: forbidden feature column(s) {bad} must not be model inputs.")
    missing = [c for c in feats if c not in df.columns]
    if missing:
        raise utils.MissingInputError(f"{p.name} is missing feature column(s): {missing}")
    if df[feats + [target]].isna().any().any():
        raise MetadataError(f"{p.name} contains missing values in features/target.")
    return df[feats].to_numpy(np.float32), df[target].to_numpy(np.float32), list(feats)

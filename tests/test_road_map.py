import math

import folium
import pytest
import requests

from src import visualization
from src.route_utils import Solution
from tests.conftest import make_line_instance


class MockOSRMResponse:
    status_code = 200

    def __init__(self, coordinates):
        waypoints = [
            tuple(map(float, coordinate.split(",")))
            for coordinate in coordinates.rsplit("/", 1)[1].split(";")
        ]
        legs = []
        for start, end in zip(waypoints, waypoints[1:]):
            midpoint = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 0.001)
            legs.append({
                "distance": 1250.0,
                "steps": [{"geometry": {"coordinates": [start, midpoint, end]}}],
            })
        self.payload = {"code": "Ok", "routes": [{"legs": legs}]}

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class MockAlternativeResponse:
    status_code = 200

    def __init__(self, coordinates):
        waypoints = [
            tuple(map(float, coordinate.split(",")))
            for coordinate in coordinates.rsplit("/", 1)[1].split(";")
        ]
        start, end = waypoints
        routes = []
        for index, (distance, duration) in enumerate(((1800.0, 360.0), (2450.0, 420.0))):
            midpoint = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + (index + 1) * 0.001)
            routes.append({
                "legs": [{
                    "distance": distance,
                    "duration": duration,
                    "steps": [{"geometry": {"coordinates": [start, midpoint, end]}}],
                }],
            })
        self.payload = {"code": "Ok", "routes": routes}

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class MockSingleRouteResponse(MockAlternativeResponse):
    def __init__(self, coordinates):
        super().__init__(coordinates)
        self.payload["routes"] = self.payload["routes"][:1]


class MockCoincidentStopsResponse:
    status_code = 200

    def __init__(self, url):
        waypoint_count = len(url.rsplit("/", 1)[1].split(";"))
        self.payload = {
            "code": "Ok",
            "routes": [{
                "legs": [
                    {"distance": 0.0, "duration": 0.0, "steps": []}
                    for _ in range(waypoint_count - 1)
                ],
            }],
        }

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def test_route_map_draws_osrm_geometry_and_shows_road_distances(monkeypatch):
    visualization._road_legs.cache_clear()
    requests_seen = []

    def mock_get(url, **kwargs):
        requests_seen.append((url, kwargs))
        return MockOSRMResponse(url)

    monkeypatch.setattr(visualization.requests, "get", mock_get)
    instance = make_line_instance(2)
    solution = Solution("OR-Tools", [[1, 2]], 0.0, {})

    rendered = visualization.build_route_map(instance, {"OR-Tools": solution}).get_root().render()

    assert len(requests_seen) == 1
    assert "0.001" in rendered
    assert "road distance 1.25 km" in rendered
    assert "3.8 road km" in rendered
    assert "OR-Tools" in rendered
    assert "Satellite" in rendered


def test_long_routes_are_chunked_and_osrm_failures_are_reported(monkeypatch):
    visualization._road_legs.cache_clear()
    requests_seen = []

    def mock_get(url, **kwargs):
        requests_seen.append(url)
        return MockOSRMResponse(url)

    monkeypatch.setattr(visualization.requests, "get", mock_get)
    coordinates = tuple((0.0, index / 1000) for index in range(165))
    legs = visualization._road_legs(coordinates)

    assert len(legs) == len(coordinates) - 1
    assert len(requests_seen) == math.ceil((len(coordinates) - 1) / (visualization.MAX_OSRM_COORDINATES - 1))
    assert all(
        len(url.rsplit("/", 1)[1].split(";")) <= visualization.MAX_OSRM_COORDINATES
        for url in requests_seen
    )

    visualization._road_legs.cache_clear()

    def fail_get(*args, **kwargs):
        raise requests.Timeout("test timeout")

    monkeypatch.setattr(visualization.requests, "get", fail_get)
    with pytest.raises(visualization.RoadRoutingError, match="Could not retrieve road directions"):
        visualization._road_legs(((0.0, 0.0), (0.0, 0.01)))


def test_alternative_routes_are_displayed_and_selection_changes_geometry_and_distance(monkeypatch):
    visualization._road_route_options.cache_clear()
    request_params = []

    def mock_get(url, **kwargs):
        request_params.append(kwargs["params"])
        return MockAlternativeResponse(url)

    monkeypatch.setattr(visualization.requests, "get", mock_get)
    instance = make_line_instance(2)
    solution = Solution("OR-Tools", [[1, 2]], 0.0, {})
    monkeypatch.setattr(
        visualization,
        "_road_legs",
        lambda coordinates: tuple(
            ((coordinates[index], coordinates[index + 1]), 500.0)
            for index in range(len(coordinates) - 1)
        ),
    )
    leg = visualization.route_map_leg_choices(instance, solution)[0]
    options = visualization.get_road_route_options(instance, leg.origin, leg.destination)

    assert request_params == [{
        "overview": "false",
        "steps": "true",
        "geometries": "geojson",
        "alternatives": "true",
    }]
    assert [option.label for option in options] == [
        "Main route (OSRM primary)",
        "Alternative road route 1",
    ]
    assert [option.distance_m for option in options] == [1800.0, 2450.0]
    assert [option.duration_s for option in options] == [360.0, 420.0]

    first_map = visualization.build_route_map(
        instance, {"OR-Tools": solution}, ["OR-Tools"], leg, options, 0
    )
    second_map = visualization.build_route_map(
        instance, {"OR-Tools": solution}, ["OR-Tools"], leg, options, 1
    )

    def highlighted_route(route_map):
        group = next(
            child for child in route_map._children.values()
            if isinstance(child, folium.map.FeatureGroup)
        )
        return next(
            child for child in group._children.values()
            if isinstance(child, folium.vector_layers.PolyLine) and child.options["weight"] == 7
        )

    def route_group(route_map):
        return next(
            child for child in route_map._children.values()
            if isinstance(child, folium.map.FeatureGroup)
        )

    first_highlight = highlighted_route(first_map)
    second_highlight = highlighted_route(second_map)
    assert first_highlight.locations == [list(point) for point in options[0].geometry]
    assert second_highlight.locations == [list(point) for point in options[1].geometry]
    assert route_group(first_map).layer_name.endswith("2.8 road km")
    assert route_group(second_map).layer_name.endswith("3.5 road km")


def test_one_route_is_returned_without_claiming_an_alternative(monkeypatch):
    visualization._road_route_options.cache_clear()
    monkeypatch.setattr(
        visualization.requests,
        "get",
        lambda url, **kwargs: MockSingleRouteResponse(url),
    )
    instance = make_line_instance(2)

    options = visualization.get_road_route_options(instance, 0, 1)

    assert len(options) == 1
    assert options[0].label == "Main route (OSRM primary)"
    assert options[0].duration_s == 360.0


def test_invalid_alternative_geometry_raises_instead_of_falling_back(monkeypatch):
    visualization._road_route_options.cache_clear()

    class InvalidGeometryResponse(MockSingleRouteResponse):
        def __init__(self, coordinates):
            super().__init__(coordinates)
            self.payload["routes"][0]["legs"][0]["steps"] = []

    monkeypatch.setattr(
        visualization.requests,
        "get",
        lambda url, **kwargs: InvalidGeometryResponse(url),
    )
    instance = make_line_instance(2)

    with pytest.raises(visualization.RoadRoutingError, match="incomplete geometry"):
        visualization.get_road_route_options(instance, 0, 1)


def test_coincident_zero_distance_stops_do_not_blank_map_or_draw_a_line(monkeypatch):
    visualization._road_legs.cache_clear()
    monkeypatch.setattr(
        visualization.requests,
        "get",
        lambda url, **kwargs: MockCoincidentStopsResponse(url),
    )
    instance = make_line_instance(1)
    instance.lng[1] = instance.lng[0]
    solution = Solution("OR-Tools", [[1]], 0.0, {})

    rendered_map = visualization.build_route_map(instance, {"OR-Tools": solution})

    lines = [
        child
        for feature in rendered_map._children.values()
        if isinstance(feature, folium.map.FeatureGroup)
        for child in feature._children.values()
        if isinstance(child, folium.vector_layers.PolyLine)
    ]
    assert lines == []

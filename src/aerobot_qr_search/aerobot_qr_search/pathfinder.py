#!/usr/bin/env python3
"""
Minimal SafePolygonPlanner.

Produces a minimal LineString path using a shrunk room polygon perimeter.
The path contains only key points: start, entry_on_perimeter, exit_on_perimeter, goal.
"""

import math
from typing import Optional, List, Tuple
from shapely.geometry import Polygon, Point, LineString
from shapely.ops import nearest_points


class SafePolygonPlanner:
    """Planner that returns a minimal LineString following a shrunk polygon perimeter."""

    def __init__(self, room_polygon: Polygon, default_margin: float = 1.5) -> None:
        self.room_polygon = room_polygon
        self.default_margin = default_margin
        self.default_safe_polygon = self._make_safe_polygon(default_margin)

    def _make_safe_polygon(self, margin: float) -> Polygon:
        safe = self.room_polygon.buffer(-margin)
        if safe.is_empty or not safe.is_valid:
            safe = self.room_polygon.buffer(-margin * 0.5)
            if safe.is_empty or not safe.is_valid:
                safe = self.room_polygon
        return safe

    def _nearest_point_on_perimeter(self, safe_poly: Polygon, point: Tuple[float, float]) -> Tuple[float, float]:
        p = Point(point)
        perimeter = safe_poly.exterior
        nearest = nearest_points(p, perimeter)[1]
        return (nearest.x, nearest.y)

    def find_path(self,
                  start: Tuple[float, float],
                  goal: Tuple[float, float],
                  distance_from_wall: Optional[float] = None,
                  tol: float = 1e-3) -> Optional[LineString]:
        """
        Compute a minimal safe LineString from start to goal.

        Returns a LineString with points [start, entry, exit, goal] with small
        duplicates removed. Returns None if a usable safe polygon cannot be built.
        """
        if distance_from_wall is None:
            safe_poly = self.default_safe_polygon
        else:
            safe_poly = self._make_safe_polygon(distance_from_wall)

        if safe_poly.is_empty:
            return None

        entry_point = self._nearest_point_on_perimeter(safe_poly, start)
        exit_point = self._nearest_point_on_perimeter(safe_poly, goal)

        coords: List[Tuple[float, float]] = []
        coords.append((float(start[0]), float(start[1])))

        def almost_equal(a: Tuple[float, float], b: Tuple[float, float], eps: float = tol) -> bool:
            return abs(a[0] - b[0]) <= eps and abs(a[1] - b[1]) <= eps

        if not almost_equal(entry_point, coords[-1]):
            coords.append((float(entry_point[0]), float(entry_point[1])))

        if not almost_equal(exit_point, coords[-1]):
            # If exit equals entry, avoid duplicating
            coords.append((float(exit_point[0]), float(exit_point[1])))

        if not almost_equal(goal, coords[-1]):
            coords.append((float(goal[0]), float(goal[1])))

        # Clean up possible consecutive duplicates
        final_coords: List[Tuple[float, float]] = []
        prev = None
        for c in coords:
            if prev is None or not almost_equal(c, prev):
                final_coords.append(c)
            prev = c

        if len(final_coords) < 2:
            return None

        return LineString(final_coords)

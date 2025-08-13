#!/usr/bin/env python3
"""
Voronoi-based path planner with safety margin from obstacles.
Provides path planning and visualization for drone navigation.
"""

import math
import heapq
import threading
from multiprocessing import Process
import time
import os
from typing import List, Tuple, Optional, Dict, Union

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import Voronoi, KDTree

from aerobot_qr_search.waypoints import WayPoint


class VoronoiPlanner:
    """
    Voronoi-based path planner that finds safe paths avoiding obstacles.
    Uses Voronoi diagram to maximize clearance from walls.
    """

    def __init__(self,
                 obstacle_points: List[Tuple[float, float]],
                 safety_margin: float = 1.0,
                 sample_step: int = 3) -> None:
        """
        Initialize Voronoi planner with obstacle points.

        Args:
            obstacle_points: list of (x, y) lidar wall points in Cartesian coordinates
            safety_margin: Minimum distance from any obstacle for vertices/edges to be valid (meters)
            sample_step: Sampling step for KD-tree queries (use every sample_step-th point)

        Raises:
            ValueError: If no obstacle points provided
        """
        self.obs = np.asarray(obstacle_points, dtype=float)
        if self.obs.size == 0:
            raise ValueError("No obstacle points provided")
        # sample for KDTree to speed up nearest-neighbor checks
        self.sample_obs = self.obs[::max(1, sample_step)]
        self.kdtree = KDTree(self.sample_obs)
        self.margin = float(safety_margin)
        # cache graph for repeated calls (invalidated if obs change externally)
        self.graph_cache: Optional[Dict[Tuple[float, float], List[Tuple[float, float]]]] = None

    # -----------------------
    # Safety checks
    # -----------------------
    def vertex_safe(self, v: Tuple[float, float]) -> bool:
        """Return True if vertex v is at least margin away from nearest obstacle."""
        dist, _ = self.kdtree.query(np.array(v))
        return dist >= self.margin

    def edge_safe(self, v1: Tuple[float, float], v2: Tuple[float, float]) -> bool:
        """
        Very simple edge safety: check mid-point clearance.
        (Could be extended to check multiple points along edge)
        """
        mid = ((v1[0] + v2[0]) / 2.0, (v1[1] + v2[1]) / 2.0)
        dist, _ = self.kdtree.query(np.array(mid))
        return dist >= self.margin

    # -----------------------
    # Graph construction
    # -----------------------
    def build_graph(self) -> Dict[Tuple[float, float], List[Tuple[float, float]]]:
        """
        Build navigation graph from Voronoi diagram edges.
        Only includes edges that maintain safety margin from obstacles.
        """
        if self.graph_cache is not None:
            return self.graph_cache

        # bounding box to avoid infinite regions
        pad = 20.0
        min_x, min_y = np.min(self.obs, axis=0) - pad
        max_x, max_y = np.max(self.obs, axis=0) + pad
        bbox_pts = [
            (min_x, min_y), (min_x, max_y), (max_x, min_y), (max_x, max_y),
            (min_x, (min_y + max_y) / 2), (max_x, (min_y + max_y) / 2),
            ((min_x + max_x) / 2, min_y), ((min_x + max_x) / 2, max_y)
        ]
        pts = np.vstack([self.obs, np.asarray(bbox_pts)])
        vor = Voronoi(pts)

        graph: Dict[Tuple[float, float], List[Tuple[float, float]]] = {}
        for ridge in vor.ridge_vertices:
            if len(ridge) != 2:
                continue
            v1_idx, v2_idx = ridge
            if v1_idx == -1 or v2_idx == -1:
                continue
            v1 = tuple(vor.vertices[v1_idx])
            v2 = tuple(vor.vertices[v2_idx])

            # safety checks
            if not self.vertex_safe(v1) or not self.vertex_safe(v2):
                continue
            if not self.edge_safe(v1, v2):
                continue

            graph.setdefault(v1, []).append(v2)
            graph.setdefault(v2, []).append(v1)

        self.graph_cache = graph
        return graph

    def interpolate_waypoints(self,
        start_wp: WayPoint,
        goal_wp: WayPoint,
        path: List[Tuple[float, float]],
    ) -> List[WayPoint]:
        """
        Choose a minimal set of waypoints from path.
        Keep start_wp and goal_wp exactly, add vertices where direction changes (corners),
        and compress smooth arcs into (start, mid, end).
        num_waypoints is ignored (kept for API compatibility).
        """
        if not path or len(path) < 2:
            return [start_wp, goal_wp]
        # thresholds (tweak if needed)
        corner_deg_threshold = 20.0   # angle >= -> explicit corner
        small_turn_deg = 8.0          # small turn considered part of arc
        arc_total_deg = 60.0          # accumulated turn to mark an arc
        arc_min_points = 4            # min points in arc sequence
        def unit(vx, vy):
            n = math.hypot(vx, vy)
            return (vx / n, vy / n) if n > 0 else (0.0, 0.0)
        def signed_angle(u, v):
            # signed angle (radians) from u to v
            cross = u[0] * v[1] - u[1] * v[0]
            dot = u[0] * v[0] + u[1] * v[1]
            return math.atan2(cross, dot)
        n = len(path)
        # directions between consecutive points
        dirs = []
        for i in range(n - 1):
            dx = path[i + 1][0] - path[i][0]
            dy = path[i + 1][1] - path[i][1]
            dirs.append(unit(dx, dy))
        # compute signed angles (degrees) at interior vertices
        angles = [0.0] * n
        for i in range(1, n - 1):
            a = signed_angle(dirs[i - 1], dirs[i])
            angles[i] = math.degrees(a)
        keep = set([0, n - 1])  # indices into path to keep
        i = 1
        while i < n - 1:
            ang = angles[i]
            absang = abs(ang)
            if absang >= corner_deg_threshold:
                # explicit corner
                keep.add(i)
                i += 1
                continue
            # attempt to accumulate small same-sign turns as an arc
            sign = 1 if ang > 0 else (-1 if ang < 0 else 0)
            if sign == 0 or absang > small_turn_deg:
                i += 1
                continue

            arc_start = i
            cumulative = ang
            j = i + 1
            while j < n - 1:
                a_j = angles[j]
                if a_j * sign <= 0 or abs(a_j) > small_turn_deg:
                    break
                cumulative += a_j
                j += 1

            arc_len = j - arc_start
            if abs(cumulative) >= arc_total_deg and arc_len + 1 >= arc_min_points:
                # mark arc: include start, middle, end indices of the arc segment
                s_idx = max(0, arc_start - 1)
                e_idx = min(n - 1, j)
                mid_idx = (s_idx + e_idx) // 2
                keep.update([s_idx, mid_idx, e_idx])
                i = j
            else:
                i += 1
        ordered = sorted(k for k in keep if 0 <= k < n)
        # build WayPoint list preserving start_wp and goal_wp exactly
        waypoints: List[WayPoint] = []
        for idx in ordered:
            x, y = path[idx]
            if idx == 0:
                continue
            elif idx == n - 1:
                waypoints.append(goal_wp)
            else:
                waypoints.append(WayPoint(x=x, y=y, z=goal_wp.z,
                                        relative_yaw_deg=0.0, hold_time_seconds=0.0))
        # remove near-duplicates
        cleaned: List[WayPoint] = []
        last_xy = None
        for wp in waypoints:
            cur = (round(wp.x, 6), round(wp.y, 6))
            if cur == last_xy:
                continue
            cleaned.append(wp)
            last_xy = cur
        # ensure start and goal are present exactly
        if not cleaned or cleaned[0] is not start_wp:
            cleaned.insert(0, start_wp)
        if cleaned[-1] is not goal_wp:
            cleaned.append(goal_wp)
        return cleaned

    def find_path(self, start: WayPoint, goal: WayPoint) -> Tuple[Optional[List[Tuple[float, float]]], Optional[List[WayPoint]]]:
        """
        Find path using A* on Voronoi graph.
        start and goal MUST be WayPoint instances.
        Returns (coords_list, waypoint_list) or (None, None).
        """
        if not isinstance(start, WayPoint) or not isinstance(goal, WayPoint):
            raise TypeError("start and goal must be WayPoint instances")

        # local euclidean distance
        def euclid(a: Tuple[float, float], b: Tuple[float, float]) -> float:
            return math.hypot(a[0] - b[0], a[1] - b[1])

        start_coord = (float(start.x), float(start.y))
        goal_coord = (float(goal.x), float(goal.y))

        graph = self.build_graph()
        if not graph:
            return None, None

        vertices = list(graph.keys())
        if not vertices:
            return None, None

        # find nearest Voronoi vertices to start/goal
        try:
            start_node = min(vertices, key=lambda v: euclid(v, start_coord))
            goal_node = min(vertices, key=lambda v: euclid(v, goal_coord))
        except Exception:
            return None, None

        # quick reject if nearest vertices are too far (heuristic)
        if euclid(start_node, start_coord) > 30.0 or euclid(goal_node, goal_coord) > 30.0:
            return None, None

        # A* search: frontier stores (priority, current_vertex, path_vertices_list)
        frontier = [(0.0, start_node, [start_node])]
        visited = set()

        while frontier:
            priority, current, path = heapq.heappop(frontier)

            if current == goal_node:
                # assemble final coordinates and adaptive waypoints
                full_path = [start_coord] + path + [goal_coord]
                waypoints = self.interpolate_waypoints(start_wp=start, goal_wp=goal, path=full_path)
                return full_path, waypoints

            if current in visited:
                continue
            visited.add(current)

            for neighbor in graph.get(current, []):
                if neighbor in visited:
                    continue
                g_cost = priority - euclid(current, start_node) + euclid(current, neighbor) if False else None
                # compute g (actual) properly: derive g from path
                # cost-so-far = sum of edge lengths along 'path'
                cost_so_far = 0.0
                for i in range(len(path) - 1):
                    cost_so_far += euclid(path[i], path[i + 1])
                # add last segment from current to neighbor
                cost_so_far += euclid(current, neighbor)
                # priority = g + h (h = euclid(neighbor, goal_node))
                new_priority = cost_so_far + euclid(neighbor, goal_node)
                heapq.heappush(frontier, (new_priority, neighbor, path + [neighbor]))

        # no path found
        return None, None


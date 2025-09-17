#!/usr/bin/env python3
"""
SafePolygonPlanner that creates paths using Voronoi diagram (medial axis).
"""

import math
import numpy as np
from typing import Optional, Tuple, List

from shapely.geometry import Polygon, Point, LineString, MultiLineString
from shapely.ops import nearest_points, unary_union
from scipy.spatial import Voronoi
import networkx as nx


class SafePolygonPlanner:
    """Planner that creates safe paths using Voronoi diagram inside polygon."""
    
    def __init__(self, room_polygon: Polygon, default_margin: float = 1.5) -> None:
        self.room_polygon = room_polygon
        self.default_margin = default_margin
        self.default_safe_polygon = self._make_safe_polygon(default_margin)
        self.voronoi_graph = None
        self.voronoi_lines = None

    @staticmethod
    def _get_coords(point_like) -> Tuple[float, float]:
        """Converts a shapely Point or a tuple/list to a tuple of coordinates."""
        if isinstance(point_like, Point):
            return (point_like.x, point_like.y)
        # Assume it's already a tuple or list of coordinates
        return point_like
    
    def _make_safe_polygon(self, margin: float) -> Polygon:
        safe = self.room_polygon.buffer(-margin)
        if hasattr(safe, 'geoms'): # MultiPolygon
            polygons = list(safe.geoms)
            safe = max(polygons, key=lambda p: p.area)
        if safe.is_empty or not safe.is_valid:
            safe = self.room_polygon.buffer(-margin * 0.5)
            if hasattr(safe, 'geoms'):
                polygons = list(safe.geoms)
                safe = max(polygons, key=lambda p: p.area)
            if safe.is_empty or not safe.is_valid:
                safe = self.room_polygon
                if hasattr(safe, 'geoms'):
                    polygons = list(safe.geoms)
                    safe = max(polygons, key=lambda p: p.area)
        return safe
    
    def _nearest_point_on_perimeter(self, safe_poly: Polygon, point: Tuple[float, float]) -> Tuple[float, float]:
        """Find nearest point on polygon perimeter."""
        p = Point(point)
        perimeter = safe_poly.exterior
        nearest = nearest_points(p, perimeter)[1]
        return (nearest.x, nearest.y)
    
    def _create_voronoi_skeleton(self, polygon: Polygon, density: float = 0.5) -> Tuple[nx.Graph, List[LineString]]:
        """Create Voronoi diagram (medial axis) inside polygon.
        
        Args:
            polygon: The polygon to create skeleton for
            density: Point density along perimeter (meters between points)
            
        Returns:
            Graph and list of LineString segments representing the skeleton
        """
        # Sample points along polygon perimeter
        if hasattr(polygon, 'geoms'):  # MultiPolygon
            polygons = list(polygon.geoms)
            polygon = max(polygons, key=lambda p: p.area)

        perimeter = polygon.exterior
        perimeter_length = perimeter.length
        num_points = max(20, int(perimeter_length / density))
        
        # Generate evenly spaced points along perimeter
        points = []
        for i in range(num_points):
            distance = (i / num_points) * perimeter_length
            point = perimeter.interpolate(distance)
            points.append([point.x, point.y])
        
        points = np.array(points)
        
        # Compute Voronoi diagram
        vor = Voronoi(points)
        
        # Filter Voronoi vertices and ridges to keep only those inside polygon
        G = nx.Graph()
        skeleton_lines = []
        
        # Add Voronoi vertices that are inside the polygon as graph nodes
        vertex_mapping = {}  # Maps Voronoi vertex index to graph node index
        node_idx = 0
        
        for i, vertex in enumerate(vor.vertices):
            point = Point(vertex)
            # Keep vertex if it's inside the original polygon (not just safe polygon)
            if polygon.contains(point):
                G.add_node(node_idx, pos=(vertex[0], vertex[1]))
                vertex_mapping[i] = node_idx
                node_idx += 1
        
        # Add Voronoi ridges as edges if both vertices are inside
        for ridge in vor.ridge_vertices:
            if ridge[0] >= 0 and ridge[1] >= 0:  # Both vertices are finite
                if ridge[0] in vertex_mapping and ridge[1] in vertex_mapping:
                    # Both vertices are inside polygon
                    v1_idx = vertex_mapping[ridge[0]]
                    v2_idx = vertex_mapping[ridge[1]]
                    
                    v1_pos = G.nodes[v1_idx]['pos']
                    v2_pos = G.nodes[v2_idx]['pos']
                    
                    # Check if the edge is inside polygon
                    line = LineString([v1_pos, v2_pos])
                    if polygon.contains(line):
                        dist = math.hypot(v1_pos[0] - v2_pos[0], v1_pos[1] - v2_pos[1])
                        G.add_edge(v1_idx, v2_idx, weight=dist)
                        skeleton_lines.append(line)
        
        # If graph is empty or disconnected, fall back to simple centroid connection
        if len(G.nodes) == 0:
            # Create a simple star pattern from centroid
            centroid = polygon.centroid
            G.add_node(0, pos=(centroid.x, centroid.y))
            
            # Add connections to perimeter sample points
            for i in range(min(8, len(points))):
                angle = (i / 8) * 2 * math.pi
                radius = min(polygon.bounds[2] - polygon.bounds[0], 
                           polygon.bounds[3] - polygon.bounds[1]) / 3
                x = centroid.x + radius * math.cos(angle)
                y = centroid.y + radius * math.sin(angle)
                
                # Find nearest point on perimeter
                perim_point = nearest_points(Point(x, y), perimeter)[1]
                if polygon.contains(LineString([centroid, perim_point])):
                    G.add_node(i+1, pos=(perim_point.x, perim_point.y))
                    G.add_edge(0, i+1, weight=centroid.distance(perim_point))
        
        return G, skeleton_lines
    
    def _find_nearest_skeleton_node(self, graph: nx.Graph, point: Tuple[float, float]) -> Optional[int]:
        """Find nearest node in skeleton graph to given point."""
        if len(graph.nodes) == 0:
            return None
        
        point_coords = self._get_coords(point)
        
        min_dist = float('inf')
        nearest_node = None
        
        for node, data in graph.nodes(data=True):
            pos = data['pos']
            dist = math.hypot(pos[0] - point_coords[0], pos[1] - point_coords[1])
            if dist < min_dist:
                min_dist = dist
                nearest_node = node
        
        return nearest_node
    
    def find_path(self,
                  start: Tuple[float, float],
                  goal: Tuple[float, float],
                  distance_from_wall: Optional[float] = None,
                  tol: float = 1e-3) -> Optional[LineString]:
        """
        Find safe path using Voronoi diagram (medial axis) inside polygon.
        
        Returns LineString following the skeleton from start to goal.
        """
        start_coords = self._get_coords(start)
        goal_coords = self._get_coords(goal)

        # Get safe polygon
        if distance_from_wall is None:
            safe_poly = self.default_safe_polygon
        else:
            safe_poly = self._make_safe_polygon(distance_from_wall)
        
        if safe_poly.is_empty:
            return None
        
        # Create Voronoi skeleton
        skeleton_graph, skeleton_lines = self._create_voronoi_skeleton(safe_poly, density=0.3)
        
        # Store for visualization
        self.voronoi_graph = skeleton_graph
        self.voronoi_lines = skeleton_lines
        
        # If graph is empty, return direct path
        if len(skeleton_graph.nodes) == 0:
            return LineString([start_coords, goal_coords])
        
        # Find nearest skeleton nodes to start and goal
        start_node = self._find_nearest_skeleton_node(skeleton_graph, start_coords)
        goal_node = self._find_nearest_skeleton_node(skeleton_graph, goal_coords)
        
        if start_node is None or goal_node is None:
            return LineString([start_coords, goal_coords])
        
        # Build complete path
        coords = [start_coords]
        
        # Add path to skeleton entry point if needed
        start_skeleton_pos = skeleton_graph.nodes[start_node]['pos']
        if math.hypot(start_skeleton_pos[0] - start_coords[0], 
                     start_skeleton_pos[1] - start_coords[1]) > tol:
            coords.append(start_skeleton_pos)
        
        # Find path through skeleton if start and goal nodes are different
        if start_node != goal_node:
            try:
                # Find shortest path through skeleton
                skeleton_path = nx.shortest_path(skeleton_graph, start_node, goal_node, weight='weight')
                
                # Add skeleton path points (skip first if it's duplicate)
                for i, node in enumerate(skeleton_path):
                    node_pos = skeleton_graph.nodes[node]['pos']
                    if i == 0 and len(coords) > 0:
                        # Check if it's duplicate of last coord
                        last = coords[-1]
                        if math.hypot(node_pos[0] - last[0], node_pos[1] - last[1]) > tol:
                            coords.append(node_pos)
                    else:
                        coords.append(node_pos)
                        
            except nx.NetworkXNoPath:
                # No path found in skeleton, try direct connection
                pass
        
        # Add path from skeleton exit point to goal if needed
        if len(coords) > 0:
            last_point = coords[-1]
            if math.hypot(goal_coords[0] - last_point[0], goal_coords[1] - last_point[1]) > tol:
                coords.append(goal_coords)
        else:
            coords.append(goal_coords)
        
        # Remove consecutive duplicates
        final_coords = []
        prev = None
        for c in coords:
            if prev is None or math.hypot(c[0] - prev[0], c[1] - prev[1]) > tol:
                final_coords.append(c)
                prev = c
        
        if len(final_coords) < 2:
            return LineString([start_coords, goal_coords])
        
        # Smooth the path by removing unnecessary intermediate points
        smoothed = self._smooth_path(final_coords, safe_poly)
        
        return LineString(smoothed)
    
    def _smooth_path(self, coords: List[Tuple[float, float]], safe_poly: Polygon) -> List[Tuple[float, float]]:
        """Smooth path by removing unnecessary points while staying inside safe polygon."""
        if len(coords) <= 2:
            return coords
        
        smoothed = [coords[0]]
        i = 0
        
        while i < len(coords) - 1:
            # Try to connect to furthest point that maintains safe connection
            furthest = i + 1
            
            for j in range(i + 2, len(coords)):
                line = LineString([coords[i], coords[j]])
                if safe_poly.contains(line):
                    furthest = j
                else:
                    break
            
            smoothed.append(coords[furthest])
            i = furthest
        
        return smoothed
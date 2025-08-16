#!/usr/bin/env python3

#!/usr/bin/env python3

"""
Safe polygon-based path planner that uses shrunk room polygon for navigation.
"""

import math
from typing import Optional, List, Tuple
from shapely.geometry import Polygon, Point
from shapely.ops import nearest_points

from aerobot_qr_search.waypoints import WayPoint


class SafePolygonPlanner:
    """Path planner using shrunk polygon perimeter as safe path."""
    
    def __init__(self, 
                 room_polygon: Polygon,
                 safety_margin: float = 1.5):
        """Initialize planner with room polygon.
        
        Args:
            room_polygon: Room boundary polygon
            safety_margin: Distance to shrink polygon for safety
        """
        self.room_polygon = room_polygon
        self.safety_margin = safety_margin
        
        # Create safe polygon by shrinking
        self.safe_polygon = room_polygon.buffer(-safety_margin)
        
        # Handle case where polygon becomes invalid after shrinking
        if self.safe_polygon.is_empty or not self.safe_polygon.is_valid:
            # Fall back to smaller margin
            self.safe_polygon = room_polygon.buffer(-safety_margin * 0.5)
            if self.safe_polygon.is_empty:
                self.safe_polygon = room_polygon  # Last resort
    
    def find_nearest_point_on_perimeter(self, point: Tuple[float, float]) -> Tuple[float, float]:
        """Find nearest point on safe polygon perimeter.
        
        Args:
            point: (x, y) coordinate
            
        Returns:
            Nearest point on perimeter
        """
        p = Point(point)
        # Get the exterior ring of the polygon
        perimeter = self.safe_polygon.exterior
        
        # Find nearest point on perimeter
        nearest = nearest_points(p, perimeter)[1]
        return (nearest.x, nearest.y)
    
    def get_path_along_perimeter(self, 
                                 start_point: Tuple[float, float],
                                 end_point: Tuple[float, float],
                                 waypoint_spacing: float = 1.0) -> List[Tuple[float, float]]:
        """Get shortest path along perimeter between two points.
        
        Args:
            start_point: Start point on perimeter
            end_point: End point on perimeter
            waypoint_spacing: Distance between waypoints
            
        Returns:
            List of waypoints along perimeter
        """
        perimeter = self.safe_polygon.exterior
        
        # Find positions along perimeter (as distances from start)
        start_dist = perimeter.project(Point(start_point))
        end_dist = perimeter.project(Point(end_point))
        total_length = perimeter.length
        
        # Determine shortest direction (clockwise or counter-clockwise)
        forward_dist = (end_dist - start_dist) % total_length
        backward_dist = (start_dist - end_dist) % total_length
        
        if forward_dist <= backward_dist:
            # Go forward
            if end_dist > start_dist:
                distances = self._generate_distances(start_dist, end_dist, waypoint_spacing)
            else:
                # Wrap around
                distances = self._generate_distances(start_dist, total_length, waypoint_spacing)
                distances.extend(self._generate_distances(0, end_dist, waypoint_spacing))
        else:
            # Go backward
            if start_dist > end_dist:
                distances = self._generate_distances_reverse(start_dist, end_dist, waypoint_spacing)
            else:
                # Wrap around
                distances = self._generate_distances_reverse(start_dist, 0, waypoint_spacing)
                distances.extend(self._generate_distances_reverse(total_length, end_dist, waypoint_spacing))
        
        # Convert distances to points
        path = []
        for dist in distances:
            point = perimeter.interpolate(dist % total_length)
            path.append((point.x, point.y))
        
        return path
    
    def _generate_distances(self, start: float, end: float, spacing: float) -> List[float]:
        """Generate distances along path."""
        distances = []
        current = start
        while current < end:
            distances.append(current)
            current += spacing
        distances.append(end)
        return distances
    
    def _generate_distances_reverse(self, start: float, end: float, spacing: float) -> List[float]:
        """Generate distances along path in reverse."""
        distances = []
        current = start
        while current > end:
            distances.append(current)
            current -= spacing
        distances.append(end)
        return distances
    
    def find_path(self, 
                  start: WayPoint, 
                  goal: WayPoint,
                  waypoint_spacing: float = 1.0) -> Tuple[Optional[List[Tuple[float, float]]], 
                                                          Optional[List[WayPoint]]]:
        """Find safe path using polygon perimeter.
        
        Args:
            start: Starting waypoint
            goal: Goal waypoint
            waypoint_spacing: Distance between waypoints
            
        Returns:
            (path, waypoints) or (None, None) if failed
        """
        start_pos = (start.x, start.y)
        goal_pos = (goal.x, goal.y)
        
        # Find entry and exit points on perimeter
        entry_point = self.find_nearest_point_on_perimeter(start_pos)
        exit_point = self.find_nearest_point_on_perimeter(goal_pos)
        
        # Build complete path
        path = [start_pos]
        waypoints = [start]
        
        # Add path to entry point if not already on perimeter
        if math.hypot(entry_point[0] - start.x, entry_point[1] - start.y) > 0.1:
            path.append(entry_point)
            waypoints.append(WayPoint(
                x=entry_point[0],
                y=entry_point[1],
                z=start.z,
                relative_yaw_deg=0.0,
                hold_time_seconds=0.0
            ))
        
        # Add path along perimeter
        if math.hypot(exit_point[0] - entry_point[0], exit_point[1] - entry_point[1]) > 0.1:
            perimeter_path = self.get_path_along_perimeter(
                entry_point, exit_point, waypoint_spacing
            )
            
            # Skip first point if it's the same as entry
            if perimeter_path and len(perimeter_path) > 1:
                for point in perimeter_path[1:]:
                    path.append(point)
                    waypoints.append(WayPoint(
                        x=point[0],
                        y=point[1],
                        z=start.z,
                        relative_yaw_deg=0.0,
                        hold_time_seconds=0.0
                    ))
        
        # Add path from exit point to goal
        if math.hypot(goal.x - exit_point[0], goal.y - exit_point[1]) > 0.1:
            # Only add exit point if it's different from last waypoint
            if not waypoints or math.hypot(
                waypoints[-1].x - exit_point[0], 
                waypoints[-1].y - exit_point[1]
            ) > 0.1:
                path.append(exit_point)
                waypoints.append(WayPoint(
                    x=exit_point[0],
                    y=exit_point[1],
                    z=goal.z,
                    relative_yaw_deg=0.0,
                    hold_time_seconds=0.0
                ))
        
        # Add goal
        path.append(goal_pos)
        waypoints.pop(0)
        waypoints.append(goal)
        
        return path, waypoints

# """
# Voronoi-based path planner with safety margin from obstacles.
# Provides efficient path planning and visualization for drone navigation.
# """

# import heapq
# import math
# from   typing import Optional

# import numpy as np
# from   scipy.spatial import Voronoi, KDTree
# from   shapely.geometry import Polygon

# from   aerobot_qr_search.waypoints import WayPoint


# class VoronoiPlanner:
#     """Voronoi-based path planner that finds safe paths avoiding obstacles.
    
#     Uses Voronoi diagram to maximize clearance from walls and provides
#     efficient path planning with configurable safety margins and waypoint spacing.
    
#     Attributes:
#         obs (np.ndarray): Array of obstacle points.
#         sample_obs (np.ndarray): Sampled obstacle points for KDTree.
#         kdtree (KDTree): KDTree for fast nearest neighbor queries.
#         margin (float): Safety margin from obstacles.
#         graph_cache (dict): Cached navigation graph.
#     """

#     def __init__(self,
#                  obstacle_points: list[tuple[float, float]],
#                  safety_margin: float = 1.0,
#                  sample_step: int = 3,
#                  boundary_poly: Polygon = None) -> None:
#         """Initialize Voronoi planner with obstacle points.

#         Args:
#             obstacle_points (list): list of (x, y) lidar wall points in Cartesian coordinates.
#             safety_margin (float, optional): Minimum distance from obstacles for valid paths.
#                                            Defaults to 1.0 meters.
#             sample_step (int, optional): Sampling step for KD-tree optimization.
#                                        Uses every sample_step-th point. Defaults to 3.
#             boundary_poly (Polygon, optional): Optional boundary polygon to make path inside of 

#         Raises:
#             ValueError: If no obstacle points provided.
#         """
#         self.obs = np.asarray(obstacle_points, dtype=float)
#         if self.obs.size == 0:
#             raise ValueError("No obstacle points provided")
            
#         # Sample for KDTree to speed up nearest-neighbor checks
#         self.sample_obs = self.obs[::max(1, sample_step)]
#         self.kdtree = KDTree(self.sample_obs)
#         self.margin = float(safety_margin)
#         self.boundary_poly = boundary_poly
        
#         # Cache graph for repeated calls (invalidated if obs change externally)
#         self.graph_cache: Optional[dict[tuple[float, float], list[tuple[float, float]]]] = None

#     def vertex_safe(self, v: tuple[float, float]) -> bool:
#         """Check if vertex is at safe distance from obstacles and inside boundary.
        
#         Args:
#             v (tuple): Vertex coordinates (x, y).
            
#         Returns:
#             bool: True if vertex is at least margin distance from nearest obstacle.
#         """
#         dist, _ = self.kdtree.query(np.array(v))
        
#         # Check distance from obstacles
#         if dist < self.margin:
#             return False
        
#         # Check if inside boundary polygon (if provided)
#         if self.boundary_poly is not None:
#             from shapely.geometry import Point
#             if not self.boundary_poly.contains(Point(v)):
#                 return False
                
#         return True

#     def edge_safe(self, v1: tuple[float, float], v2: tuple[float, float]) -> bool:
#         """Check if edge between two vertices is safe from obstacles and inside boundary.
        
#         Uses midpoint approximation for efficiency. Could be extended to check
#         multiple points along edge for higher accuracy.
        
#         Args:
#             v1 (tuple): First vertex coordinates (x, y).
#             v2 (tuple): Second vertex coordinates (x, y).
            
#         Returns:
#             bool: True if edge maintains safety margin from obstacles.
#         """
#         mid = ((v1[0] + v2[0]) * 0.5, (v1[1] + v2[1]) * 0.5)
#         dist, _ = self.kdtree.query(np.array(mid))
        
#         if dist < self.margin:
#             return False
        
#         # Check if edge is inside boundary polygon
#         if self.boundary_poly is not None:
#             from shapely.geometry import LineString
#             edge = LineString([v1, v2])
#             if not self.boundary_poly.contains(edge):
#                 return False
                
#         return True

#     def build_graph(self) -> dict[tuple[float, float], list[tuple[float, float]]]:
#         """Build navigation graph from Voronoi diagram edges.
        
#         Creates a graph where vertices are Voronoi diagram vertices and edges
#         connect adjacent vertices that maintain safety margin from obstacles.
#         Uses caching for efficiency on repeated calls.
        
#         Returns:
#             dict: Navigation graph where keys are vertex coordinates and values
#                  are lists of connected neighbor coordinates.
#         """
#         if self.graph_cache is not None:
#             return self.graph_cache

#         # Create bounding box to avoid infinite regions
#         pad = 20.0
#         min_x, min_y = np.min(self.obs, axis=0) - pad
#         max_x, max_y = np.max(self.obs, axis=0) + pad
        
#         bbox_pts = [
#             (min_x, min_y), (min_x, max_y), (max_x, min_y), (max_x, max_y),
#             (min_x, (min_y + max_y) * 0.5), (max_x, (min_y + max_y) * 0.5),
#             ((min_x + max_x) * 0.5, min_y), ((min_x + max_x) * 0.5, max_y)
#         ]
        
#         pts = np.vstack([self.obs, np.asarray(bbox_pts)])
#         vor = Voronoi(pts)

#         graph: dict[tuple[float, float], list[tuple[float, float]]] = {}
        
#         for ridge in vor.ridge_vertices:
#             if len(ridge) != 2:
#                 continue
#             v1_idx, v2_idx = ridge
#             if v1_idx == -1 or v2_idx == -1:
#                 continue
                
#             v1 = tuple(vor.vertices[v1_idx])
#             v2 = tuple(vor.vertices[v2_idx])

#             # Apply safety checks
#             if not (self.vertex_safe(v1) and self.vertex_safe(v2) and self.edge_safe(v1, v2)):
#                 continue

#             graph.setdefault(v1, []).append(v2)
#             graph.setdefault(v2, []).append(v1)

#         self.graph_cache = graph
#         return graph

#     def _filter_waypoints_by_spacing(self, waypoints: list[WayPoint], 
#                                     min_spacing: float) -> list[WayPoint]:
#         """Filter waypoints to maintain minimum spacing between consecutive points.
        
#         Args:
#             waypoints (list): list of waypoints to filter.
#             min_spacing (float): Minimum distance between consecutive waypoints.
            
#         Returns:
#             list: Filtered waypoints with minimum spacing maintained.
#         """
#         if not waypoints or len(waypoints) <= 2:
#             return waypoints

#         filtered = [waypoints[0]]  # Always keep start point
        
#         # Process intermediate points (excluding last)
#         for wp in waypoints[1:-1]:  # Exclude the last point from loop
#             last_wp = filtered[-1]
            
#             # Calculate 2D distance (ignoring Z for path planning)
#             dx = wp.x - last_wp.x
#             dy = wp.y - last_wp.y
#             distance = math.sqrt(dx * dx + dy * dy)
            
#             if distance >= min_spacing:
#                 filtered.append(wp)
        
#         # Check if last waypoint should be added
#         if len(waypoints) > 1:
#             last_wp_filtered = filtered[-1]
#             final_wp = waypoints[-1]
            
#             dx = final_wp.x - last_wp_filtered.x
#             dy = final_wp.y - last_wp_filtered.y
#             distance = math.sqrt(dx * dx + dy * dy)
            
#             # Only add final waypoint if it's not the same as the last filtered
#             # OR if it's far enough from the last filtered point
#             if last_wp_filtered != final_wp:
#                 if distance >= min_spacing:
#                     filtered.append(final_wp)
#                 else:
#                     # Replace the last filtered point with the final waypoint
#                     # This ensures we always reach the goal
#                     filtered[-1] = final_wp
        
#         return filtered

#     def _interpolate_waypoints_optimized(self,
#                                         start_wp: WayPoint,
#                                         goal_wp: WayPoint,
#                                         path: list[tuple[float, float]],
#                                         waypoint_spacing: float) -> list[WayPoint]:
#         """Create optimized waypoint list from path with smart corner detection.
        
#         Analyzes path for direction changes and creates minimal set of waypoints
#         while maintaining specified spacing constraints.
        
#         Args:
#             start_wp (WayPoint): Starting waypoint with all navigation parameters.
#             goal_wp (WayPoint): Goal waypoint with all navigation parameters.
#             path (list): list of (x, y) coordinates from path planning.
#             waypoint_spacing (float): Minimum spacing between waypoints.
            
#         Returns:
#             list: Optimized list of waypoints for navigation.
#         """
#         if not path or len(path) < 2:
#             return [start_wp, goal_wp]

#         # Optimization parameters
#         corner_threshold_deg = 20.0
#         small_turn_deg = 8.0
#         arc_total_deg = 60.0
#         arc_min_points = 4

#         def unit_vector(vx: float, vy: float) -> tuple[float, float]:
#             """Calculate unit vector from components."""
#             norm = math.hypot(vx, vy)
#             return (vx / norm, vy / norm) if norm > 0 else (0.0, 0.0)

#         def signed_angle_deg(u: tuple[float, float], v: tuple[float, float]) -> float:
#             """Calculate signed angle in degrees between two unit vectors."""
#             cross = u[0] * v[1] - u[1] * v[0]
#             dot = u[0] * v[0] + u[1] * v[1]
#             return math.degrees(math.atan2(cross, dot))

#         n = len(path)
        
#         # Calculate direction vectors between consecutive points
#         directions = []
#         for i in range(n - 1):
#             dx = path[i + 1][0] - path[i][0]
#             dy = path[i + 1][1] - path[i][1]
#             directions.append(unit_vector(dx, dy))

#         # Calculate turn angles at each interior vertex
#         angles = [0.0] * n
#         for i in range(1, n - 1):
#             angles[i] = signed_angle_deg(directions[i - 1], directions[i])

#         # Find important vertices to keep
#         keep_indices = {0, n - 1}  # Always keep start and end
#         i = 1
        
#         while i < n - 1:
#             angle = angles[i]
#             abs_angle = abs(angle)
            
#             if abs_angle >= corner_threshold_deg:
#                 # Sharp corner - keep this point
#                 keep_indices.add(i)
#                 i += 1
#                 continue

#             # Try to find arc sequence
#             sign = 1 if angle > 0 else (-1 if angle < 0 else 0)
#             if sign == 0 or abs_angle > small_turn_deg:
#                 i += 1
#                 continue

#             arc_start = i
#             cumulative_angle = angle
#             j = i + 1
            
#             # Accumulate small turns of same sign
#             while j < n - 1:
#                 angle_j = angles[j]
#                 if angle_j * sign <= 0 or abs(angle_j) > small_turn_deg:
#                     break
#                 cumulative_angle += angle_j
#                 j += 1

#             arc_length = j - arc_start
            
#             # If significant arc found, keep start, middle, and end
#             if abs(cumulative_angle) >= arc_total_deg and arc_length + 1 >= arc_min_points:
#                 start_idx = max(0, arc_start - 1)
#                 end_idx = min(n - 1, j)
#                 mid_idx = (start_idx + end_idx) // 2
#                 keep_indices.update([start_idx, mid_idx, end_idx])
#                 i = j
#             else:
#                 i += 1

#         # Build waypoint list from selected indices
#         ordered_indices = sorted(keep_indices)
#         waypoints = []
        
#         for idx in ordered_indices:
#             x, y = path[idx]
#             if idx == 0:
#                 waypoints.append(start_wp)
#             elif idx == n - 1:
#                 waypoints.append(goal_wp)
#             else:
#                 waypoints.append(WayPoint(
#                     x=x, y=y, z=goal_wp.z,
#                     relative_yaw_deg=0.0, 
#                     hold_time_seconds=0.0
#                 ))

#         # Apply spacing filter to maintain minimum distance
#         return self._filter_waypoints_by_spacing(waypoints, waypoint_spacing)

#     def find_path(self, start: WayPoint, goal: WayPoint, 
#                   waypoint_spacing: float = 1.0) -> tuple[Optional[list[tuple[float, float]]], Optional[list[WayPoint]]]:
#         """Find optimal path using A* algorithm on Voronoi graph.
        
#         Searches for path that maximizes clearance from obstacles while
#         minimizing total distance. Returns both coordinate path and
#         optimized waypoints for navigation.
        
#         Args:
#             start (WayPoint): Starting waypoint with full navigation parameters.
#             goal (WayPoint): Goal waypoint with full navigation parameters.
#             waypoint_spacing (float, optional): Minimum spacing between output waypoints.
#                                                Defaults to 1.0 meters.
                                               
#         Returns:
#             tuple: (coordinate_path, waypoint_list) where coordinate_path is list of
#                   (x, y) tuples and waypoint_list is optimized WayPoint objects.
#                   Returns (None, None) if no path found.
                  
#         Raises:
#             TypeError: If start or goal are not WayPoint instances.
#         """
#         if not isinstance(start, WayPoint) or not isinstance(goal, WayPoint):
#             raise TypeError("start and goal must be WayPoint instances")

#         start_coord = (float(start.x), float(start.y))
#         goal_coord = (float(goal.x), float(goal.y))

#         graph = self.build_graph()
#         if not graph:
#             return None, None

#         vertices = list(graph.keys())
#         if not vertices:
#             return None, None

#         # Find nearest Voronoi vertices to start and goal
#         def euclidean_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
#             """Calculate Euclidean distance between two points."""
#             return math.hypot(a[0] - b[0], a[1] - b[1])

#         try:
#             start_node = min(vertices, key=lambda v: euclidean_distance(v, start_coord))
#             goal_node = min(vertices, key=lambda v: euclidean_distance(v, goal_coord))
#         except Exception:
#             return None, None

#         # Reject if nearest vertices are too far (indicates disconnected areas)
#         max_connection_distance = 30.0
#         if (euclidean_distance(start_node, start_coord) > max_connection_distance or 
#             euclidean_distance(goal_node, goal_coord) > max_connection_distance):
#             return None, None

#         # A* search implementation
#         # Priority queue: (f_cost, current_vertex, path_so_far)
#         frontier = [(0.0, start_node, [start_node])]
#         visited = set()
#         g_costs = {start_node: 0.0}  # Track actual costs for efficiency

#         while frontier:
#             f_cost, current, path = heapq.heappop(frontier)

#             if current == goal_node:
#                 # Construct final path and waypoints
#                 full_path = [start_coord] + path + [goal_coord]
#                 waypoints = self._interpolate_waypoints_optimized(
#                     start, goal, full_path, waypoint_spacing
#                 )
#                 return full_path, waypoints

#             if current in visited:
#                 continue
#             visited.add(current)

#             current_g_cost = g_costs[current]

#             for neighbor in graph.get(current, []):
#                 if neighbor in visited:
#                     continue

#                 # Calculate new g_cost (distance from start)
#                 edge_cost = euclidean_distance(current, neighbor)
#                 new_g_cost = current_g_cost + edge_cost

#                 # Skip if we've found a better path to this neighbor
#                 if neighbor in g_costs and new_g_cost >= g_costs[neighbor]:
#                     continue

#                 g_costs[neighbor] = new_g_cost
#                 h_cost = euclidean_distance(neighbor, goal_coord)  # Heuristic
#                 f_cost = new_g_cost + h_cost

#                 heapq.heappush(frontier, (f_cost, neighbor, path + [neighbor]))

#         # No path found
#         return None, None
#!/usr/bin/env python3
"""
Voronoi-based path planner with safety margin from obstacles.
Provides path planning and visualization for drone navigation.
"""

import math
import heapq
import threading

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
                 obstacle_points: np.ndarray, 
                 safety_margin: float = 1.0,
                 sample_step: int = 3) -> None:
        """
        Initialize Voronoi planner with obstacle points.
        
        Args:
            obstacle_points: Nx2 array of lidar wall points in Cartesian coordinates
            safety_margin: Minimum distance from any obstacle for vertices/edges to be valid (meters)
            sample_step: Sampling step for KD-tree queries (use every sample_step-th point)
        
        Raises:
            ValueError: If no obstacle points provided
        """
        self.obs = obstacle_points
        if len(self.obs) == 0:
            raise ValueError("No obstacle points provided")
        self.sample_obs = self.obs[::sample_step]
        self.kdtree = KDTree(self.sample_obs)
        self.margin = safety_margin
        self.graph_cache: dict[tuple[float, float], list[tuple[float, float]]] = None
    
    def vertex_safe(self, v: tuple[float, float]) -> bool:
        """
        Check if vertex is at safe distance from obstacles.
        
        Args:
            v: Vertex coordinates (x, y)
            
        Returns:
            True if vertex is at least safety_margin away from nearest obstacle
        """
        dist, _ = self.kdtree.query(np.array(v))
        return dist >= self.margin
    
    def edge_safe(self, v1: tuple[float, float], v2: tuple[float, float]) -> bool:
        """
        Check if edge between two vertices is safe.
        
        Args:
            v1: First vertex coordinates (x, y)
            v2: Second vertex coordinates (x, y)
            
        Returns:
            True if edge midpoint is at safe distance from obstacles
        """
        mid = ((v1[0] + v2[0]) / 2.0, (v1[1] + v2[1]) / 2.0)
        dist, _ = self.kdtree.query(np.array(mid))
        return dist >= self.margin
    
    def build_graph(self) -> dict[tuple[float, float], list[tuple[float, float]]]:
        """
        Build navigation graph from Voronoi diagram edges.
        Only includes edges that maintain safety margin from obstacles.
        
        Returns:
            dictionary mapping vertices to their connected neighbors
        """
        # Use cached graph if available
        if self.graph_cache is not None:
            return self.graph_cache
            
        # Add bounding box to avoid infinite Voronoi regions
        pad = 20.0
        min_x, min_y = np.min(self.obs, axis=0) - pad
        max_x, max_y = np.max(self.obs, axis=0) + pad
        bbox_pts = [
            (min_x, min_y), (min_x, max_y), (max_x, min_y), (max_x, max_y),
            (min_x, (min_y + max_y) / 2), (max_x, (min_y + max_y) / 2),
            ((min_x + max_x) / 2, min_y), ((min_x + max_x) / 2, max_y)
        ]
        pts = np.vstack([self.obs, bbox_pts])
        vor = Voronoi(pts)
        
        graph = {}
        for (v1_idx, v2_idx) in vor.ridge_vertices:
            if v1_idx == -1 or v2_idx == -1:
                continue
            v1 = tuple(vor.vertices[v1_idx])
            v2 = tuple(vor.vertices[v2_idx])
            # Check if both vertices and edge are safe
            if not self.vertex_safe(v1) or not self.vertex_safe(v2):
                continue
            if not self.edge_safe(v1, v2):
                continue
            # Add bidirectional edge
            graph.setdefault(v1, []).append(v2)
            graph.setdefault(v2, []).append(v1)
            
        self.graph_cache = graph
        return graph
    
    @staticmethod
    def euclid(a: tuple[float, float], b: tuple[float, float]) -> float:
        """
        Calculate Euclidean distance between two points.
        
        Args:
            a: First point (x, y)
            b: Second point (x, y)
            
        Returns:
            Euclidean distance
        """
        return math.hypot(a[0] - b[0], a[1] - b[1])
    
    def interpolate_waypoints(self, 
                            path: list[tuple[float, float]], 
                            num_waypoints: int,
                            z: float = 2.0,
                            hold_time: float = 1.5) -> list[WayPoint]:
        """
        Interpolate path to create evenly spaced waypoints.
        
        Args:
            path: list of (x, y) coordinates forming the path
            num_waypoints: Number of waypoints to generate (minimum 2)
            z: Altitude for all waypoints
            hold_time: Hold time at each waypoint in seconds
            
        Returns:
            list of evenly spaced waypoints along the path
        """
        if not path or num_waypoints < 2:
            return []
            
        if num_waypoints == 2:
            return [
                WayPoint(x=path[0][0], y=path[0][1], z=z, relative_yaw_deg=0.0, hold_time_seconds=hold_time),
                WayPoint(x=path[-1][0], y=path[-1][1], z=z, relative_yaw_deg=0.0, hold_time_seconds=hold_time)
            ]
        
        # Calculate total path length
        total_length = 0.0
        segment_lengths = []
        for i in range(len(path) - 1):
            length = self.euclid(path[i], path[i + 1])
            segment_lengths.append(length)
            total_length += length
            
        if total_length == 0:
            return [WayPoint(x=path[0][0], y=path[0][1], z=z, relative_yaw_deg=0.0, hold_time_seconds=hold_time)] * num_waypoints
        
        # Calculate spacing between waypoints
        spacing = total_length / (num_waypoints - 1)
        waypoints = []
        segment_idx = 0
        segment_start_dist = 0.0
        
        for i in range(num_waypoints):
            target_dist = i * spacing
            
            # Find which segment contains this distance
            while segment_idx < len(segment_lengths) - 1 and segment_start_dist + segment_lengths[segment_idx] < target_dist:
                segment_start_dist += segment_lengths[segment_idx]
                segment_idx += 1
            
            # Interpolate within segment
            if segment_idx < len(segment_lengths):
                segment_progress = (target_dist - segment_start_dist) / max(segment_lengths[segment_idx], 0.001)
                segment_progress = max(0.0, min(1.0, segment_progress))
                p1 = path[segment_idx]
                p2 = path[segment_idx + 1]
                x = p1[0] + (p2[0] - p1[0]) * segment_progress
                y = p1[1] + (p2[1] - p1[1]) * segment_progress
            else:
                x, y = path[-1]
                
            waypoints.append(WayPoint(
                x=x, y=y, z=z,
                relative_yaw_deg=0.0,
                hold_time_seconds=hold_time
            ))
            
        return waypoints
    
    def find_path(self, 
                  start: tuple[float, float], 
                  goal: tuple[float, float],
                  num_waypoints: int = 10,
                  z: float = 2.0,
                  hold_time: float = 1.5) -> tuple[list[tuple[float, float]], list[WayPoint]]:
        """
        Find shortest safe path from start to goal using A* on Voronoi graph.
        
        Args:
            start: Start position (x, y)
            goal: Goal position (x, y)
            num_waypoints: Number of waypoints to generate along path
            z: Altitude for waypoints
            hold_time: Hold time at each waypoint
            
        Returns:
            tuple of (path, waypoints) where:
                - path: list of (x, y) coordinates or None if no path found
                - waypoints: list of WayPoint objects or None if no path found
        """
        graph = self.build_graph()
        if not graph:
            return None, None
        
        vertices = list(graph.keys())
        # Find nearest graph vertices to start and goal
        start_node = min(vertices, key=lambda v: self.euclid(v, start))
        goal_node = min(vertices, key=lambda v: self.euclid(v, goal))
        
        # Check if nodes are reasonably close to requested points
        if self.euclid(start_node, start) > 30.0 or self.euclid(goal_node, goal) > 30.0:
            return None, None
        
        # A* search
        frontier = [(0.0, start_node, [start_node])]
        visited = set()
        
        while frontier:
            cost, current, path = heapq.heappop(frontier)
            if current == goal_node:
                # Found path - add actual start and goal
                full_path = [start] + path + [goal]
                waypoints = self.interpolate_waypoints(full_path, num_waypoints, z, hold_time)
                return full_path, waypoints
                
            if current in visited:
                continue
            visited.add(current)
            
            for neighbor in graph.get(current, []):
                if neighbor in visited:
                    continue
                new_cost = cost + self.euclid(current, neighbor)
                priority = new_cost + self.euclid(neighbor, goal_node)
                heapq.heappush(frontier, (priority, neighbor, path + [neighbor]))
        
        return None, None
    
    def visualize_path(self,
                      path: list[tuple[float, float]] = None,
                      waypoints: list[WayPoint] = None,
                      title: str = "Voronoi Path Planning",
                      show_graph: bool = True,
                      block: bool = True) -> None:
        """
        Visualize the path and Voronoi graph.
        
        Args:
            path: Path as list of (x, y) coordinates
            waypoints: list of waypoints to display
            title: Plot title
            show_graph: Whether to show Voronoi graph edges
            block: Whether to block execution until window is closed
        """
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.set_title(f"{title} (Safety Margin: {self.margin}m)")
        
        # Plot obstacles
        ax.scatter(self.obs[:, 0], self.obs[:, 1], 
                  s=3, c='red', alpha=0.5, label='Obstacles')
        
        # Plot Voronoi graph if requested
        if show_graph:
            try:
                graph = self.build_graph()
                drawn_edges = set()
                for v, neighbors in graph.items():
                    for u in neighbors:
                        edge_key = tuple(sorted((v, u)))
                        if edge_key not in drawn_edges:
                            drawn_edges.add(edge_key)
                            xs = [v[0], u[0]]
                            ys = [v[1], u[1]]
                            ax.plot(xs, ys, c='gray', linewidth=0.5, alpha=0.3)
                
                # Plot Voronoi vertices
                if graph:
                    vertices = np.array(list(graph.keys()))
                    ax.scatter(vertices[:, 0], vertices[:, 1], s=5, c='orange', 
                              alpha=0.3, label='Voronoi vertices')
            except Exception as e:
                print(f"Could not visualize Voronoi graph: {e}")
        
        # Plot path if provided
        if path:
            path_arr = np.array(path)
            ax.plot(path_arr[:, 0], path_arr[:, 1], 'g-', linewidth=2, 
                   label='Path', zorder=4)
            # Mark start and goal
            ax.scatter(path[0][0], path[0][1], c='green', s=100, marker='*', 
                      zorder=5, label='Start')
            ax.scatter(path[-1][0], path[-1][1], c='blue', s=100, marker='*', 
                      zorder=5, label='Goal')
            
            # Calculate path length
            path_length = sum(self.euclid(path[i], path[i+1]) for i in range(len(path)-1))
            info_text = f'Path Length: {path_length:.2f}m'
            
            # Plot waypoints if provided
            if waypoints:
                wp_x = [wp.x for wp in waypoints]
                wp_y = [wp.y for wp in waypoints]
                ax.scatter(wp_x, wp_y, c='lime', s=50, marker='o', 
                          zorder=5, label=f'Waypoints ({len(waypoints)})')
                # Number waypoints
                for i, wp in enumerate(waypoints):
                    ax.annotate(str(i), (wp.x, wp.y), fontsize=8, 
                              xytext=(2, 2), textcoords='offset points')
                info_text += f'\nWaypoints: {len(waypoints)}'
            
            # Add info text
            ax.text(0.02, 0.98, info_text,
                   transform=ax.transAxes, fontsize=10, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        # Set plot limits
        margin = 2.0
        min_x, min_y = np.min(self.obs, axis=0) - margin
        max_x, max_y = np.max(self.obs, axis=0) + margin
        ax.set_xlim(min_x, max_x)
        ax.set_ylim(min_y, max_y)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right')
        ax.set_xlabel('X (meters)')
        ax.set_ylabel('Y (meters)')
        
        plt.tight_layout()
        plt.show(block=block)
    
    def visualize_path_threaded(self,
                               path: list[tuple[float, float]] = None,
                               waypoints: list[WayPoint] = None,
                               title: str = "Voronoi Path Planning",
                               show_graph: bool = True) -> threading.Thread:
        """
        Visualize path in a separate thread.
        
        Args:
            path: Path as list of (x, y) coordinates
            waypoints: list of waypoints to display
            title: Plot title
            show_graph: Whether to show Voronoi graph edges
            
        Returns:
            Thread object running the visualization
        """
        thread = threading.Thread(
            target=self.visualize_path,
            args=(path, waypoints, title, show_graph, True),
            daemon=False
        )
        thread.start()
        return thread


def get_cartesian_points(ranges: list[float], angles: list[float]) -> np.ndarray:
    """
    Convert polar scan (range, angle) to Cartesian (x, y) coordinates.
    
    Args:
        ranges: list of distances in meters
        angles: list of angles in radians
        
    Returns:
        NumPy array of shape (N, 2) with Cartesian coordinates
    """
    points = [(r * math.cos(theta), r * math.sin(theta)) 
              for r, theta in zip(ranges, angles)]
    return np.array(points, dtype=float)


# # Example usage
# if __name__ == "__main__":
#     # Example with mock data
#     ranges = RANGES
#     angles = ANGLES
    
#     # Convert to Cartesian
#     points = get_cartesian_points(ranges, angles)
    
#     # Create planner
#     planner = VoronoiPlanner(points, safety_margin=1.0, sample_step=7)
    
#     # Find path
#     start = (0.0, 0.0)
#     goal = (1.25, 2.0)
#     path, waypoints = planner.find_path(start, goal, num_waypoints=4)
    
#     if path and waypoints:
#         print(f"Path found with {len(waypoints)} waypoints:")
#         for i, wp in enumerate(waypoints):
#             print(f"  {i}: ({wp.x:.2f}, {wp.y:.2f}, {wp.z:.2f})")
        
#         # Visualize
#         planner.visualize_path(path, waypoints, title="Example Path")
#     else:
#         print("No path found")
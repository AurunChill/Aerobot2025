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

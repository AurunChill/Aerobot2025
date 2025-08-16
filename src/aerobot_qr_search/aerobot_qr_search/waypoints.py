#!/usr/bin/env python3

"""
Waypoint class for drone navigation
"""

import math

from   dataclasses import dataclass
from   shapely.geometry import LineString, Point


@dataclass
class WayPoint:
    """Represents a waypoint in 3D space with navigation parameters.
    
    A waypoint defines a specific location in 3D space using ENU coordinate system
    with additional navigation parameters like yaw orientation and hold time.

    Attribute "relative_yaw_deg" describes how much the drone must turn, in degrees, relative to its current yaw.

    Attributes:
        x (float): X coordinate in meters (East direction in ENU).
        y (float): Y coordinate in meters (North direction in ENU).
        z (float): Z coordinate in meters (Up direction in ENU).
        relative_yaw_deg (float): Relative yaw angle in degrees (ENU coordinate system).
        hold_time_seconds (float): Time to hold at this waypoint in seconds.
    """
    x: float
    y: float
    z: float
    relative_yaw_deg: float  # ENU coordinate system
    hold_time_seconds: float

    def in_range(self, other: "WayPoint", radius: float, axes: str = "xyz") -> bool:
        """Check if another waypoint is within specified radius of this waypoint.
        
        Args:
            other (WayPoint): The waypoint to check distance to.
            radius (float): Maximum distance threshold.
            axes (str): Axes to consider for distance calculation. 
                       Must be a combination of 'x', 'y', 'z'. Defaults to "xyz".
        
        Returns:
            bool: True if the other waypoint is within radius on specified axes,
                 False otherwise.
        """
        if not set(axes) <= {"x", "y", "z"}: # Check if axes are valid
            return False
        return all(
            abs(getattr(self, a) - getattr(other, a)) <= radius # Check if distance is within threshold
            for a in set(axes)
        )

    def dist_to(self, x: float, y: float, z: float) -> float:
        """Calculate Euclidean distance from this waypoint to given coordinates.
        
        Args:
            x (float): Target X coordinate.
            y (float): Target Y coordinate.
            z (float): Target Z coordinate.
        
        Returns:
            float: Euclidean distance in meters.
        """
        dx = self.x - x
        dy = self.y - y
        dz = self.z - z
        return math.sqrt(dx**2 + dy**2 + dz**2)

    def __mul__(self, times: int) -> list["WayPoint"]:
        """Create a list with this waypoint repeated multiple times.
        
        Args:
            times (int): Number of times to repeat the waypoint.
        
        Returns:
            list[WayPoint]: list containing this waypoint repeated 'times' times.
        
        Raises:
            TypeError: If times is not an integer.
            ValueError: If times is negative.
        """
        if not isinstance(times, int):
            raise TypeError("Multiplication must be integer")
        if times < 0:
            raise ValueError("Multiplication must be positive")
        return [self] * times

    def __repr__(self):
        """Return string representation of the waypoint.
        
        Returns:
            str: String representation showing all waypoint attributes.
        """
        return (f"WayPoint(x={self.x}, y={self.y}, z={self.z}, "
                f"relative_yaw_deg={self.relative_yaw_deg}, "
                f"hold_time_seconds={self.hold_time_seconds})")


def path_to_waypoints(
    path: LineString,
    waypoint_spacing: float = 0.5,
    scan_height: float = 1.5,
    hold_time_seconds: float = 1
) -> list[WayPoint]:
    """Convert a LineString path to a list of waypoints for drone navigation.
    
    Takes a Shapely LineString representing a path and converts it to waypoints
    suitable for drone navigation. Points that are too close together are filtered
    out based on the waypoint_spacing parameter.
    
    Args:
        path (LineString): Shapely LineString representing the path to follow.
        waypoint_spacing (float, optional): Minimum distance between waypoints in meters.
                                          Defaults to 0.5.
        scan_height (float, optional): Height (Z coordinate) for all waypoints in meters.
                                     Defaults to 1.5.
        hold_time_seconds (float, optional): Time to hold at each waypoint in seconds.
                                           Defaults to 1.
    
    Returns:
        list[WayPoint]: list of waypoints representing the path. Returns empty list
                       if input path is empty.
    """
    if path.is_empty:
        return []
    
    coords = list(path.coords)
    waypoints = []
    
    # Filter out points that are too close
    filtered = [coords[0]]
    for coord in coords[1:]:
        dist = Point(filtered[-1]).distance(Point(coord))
        if dist >= waypoint_spacing:
            filtered.append(coord)
    
    # Create waypoints
    for (x, y) in filtered:
        waypoints.append(WayPoint(x, y, scan_height, 0.0, hold_time_seconds))
    
    return waypoints

def waypoints_to_path(waypoints: list["WayPoint"]) -> list[tuple[float, float]]:
    """Convert a list of waypoints to a path represented as a list of (x, y) coordinates.

    Args:
        waypoints (list[WayPoint]): List of waypoints to convert.

    Returns:
        list[tuple[float, float]]: List of (x, y) coordinates representing the path.
    """
    return [(wp.x, wp.y) for wp in waypoints]
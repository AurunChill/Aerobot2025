import math
from dataclasses import dataclass

from shapely.geometry import LineString, Point


@dataclass
class WayPoint:
    x: float
    y: float
    z: float
    relative_yaw_deg: float # ENU coordinate system
    hold_time_seconds: float

    def in_range(self, other: "WayPoint", radius: float, axes: str = "xyz") -> bool:
        """Check if another waypoint is in range of this waypoint"""
        wanted = set(axes)
        if not wanted <= {"x", "y", "z"}:
            return False
        return all(
            abs(getattr(self, a) - getattr(other, a)) <= radius
            for a in wanted
        )
    
    def dist_to(self, x: float, y: float, z: float) -> float:
        """Return Euclidean distance from this WayPoint to the given (x, y, z)."""
        dx = self.x - x
        dy = self.y - y
        dz = self.z - z
        return math.sqrt(dx * dx + dy * dy + dz * dz)
        
    def __mul__(self, times: int) -> list["WayPoint"]:
        """Repeat waypoint multiple times"""
        if not isinstance(times, int):
            raise TypeError("Multiplication must be integer")
        if times < 0:
            raise ValueError("Multiplication must be positive")
        return [self] * times
    
    def __repr__(self):
        """Waypoint representation"""
        return f"WayPoint(x={self.x}, y={self.y}, z={self.z}, relative_yaw_deg={self.relative_yaw_deg}, hold_time_seconds={self.hold_time_seconds})"
    
def path_to_waypoints(
        path: LineString, 
        waypoint_spacing: float = 0.5, scan_height: float = 1.5,
        hold_time_seconds: float = 1
    ) -> list[WayPoint]:
    """Converts path to waypoints for the drone"""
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

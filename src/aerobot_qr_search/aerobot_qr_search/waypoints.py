import math
from dataclasses import dataclass

from shapely.geometry import LineString, Point


@dataclass
class WayPoint:
    x: float
    y: float
    z: float
    relative_yaw_deg: float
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
    
    def __repr__(self):
        return f"WayPoint(x={self.x}, y={self.y}, z={self.z}, relative_yaw_deg={self.relative_yaw_deg}, hold_time_seconds={self.hold_time_seconds})"
    
def path_to_waypoints(
        path: LineString, initial_yaw: float = 0.0, 
        waypoint_spacing: float = 0.5, scan_height: float = 1.5,
        hold_time_seconds: float = 1
    ) -> list[WayPoint]:
    """Converts path to waypoints for the drone"""
    if path.is_empty:
        return []
    coords = list(path.coords)
    waypoints = []
    current_yaw = initial_yaw
    # Filter out points that are too close
    filtered = [coords[0]]
    for coord in coords[1:]:
        dist = Point(filtered[-1]).distance(Point(coord))
        if dist >= waypoint_spacing:
            filtered.append(coord)
    # Create waypoints
    for i, (x, y) in enumerate(filtered):
        if i < len(filtered) - 1:
            # Calculate direction to next point
            dx = filtered[i+1][0] - x
            dy = filtered[i+1][1] - y
            target_yaw = math.degrees(math.atan2(dy, dx))
            
            # Relative yaw
            relative_yaw = target_yaw - current_yaw
            while relative_yaw > 180: relative_yaw -= 360
            while relative_yaw < -180: relative_yaw += 360
            
            current_yaw = target_yaw
        else:
            relative_yaw = 0.0
        waypoints.append(WayPoint(x, y, scan_height, relative_yaw, hold_time_seconds))
    return waypoints

import math
from dataclasses import dataclass

from rclpy.node import Node
import numpy as np
import matplotlib.pyplot as plt
from sensor_msgs.msg import LaserScan
from shapely.geometry import Polygon, LineString, MultiPolygon, Point
from shapely.affinity import rotate

from aerobot_qr_search.mavros_sensors import MavrosSensor
from aerobot_qr_search.waypoints import WayPoint, path_to_waypoints


import math
import matplotlib.pyplot as plt
import numpy as np
from dataclasses import dataclass


@dataclass
class Gap:
    x1: float
    y1: float
    x2: float
    y2: float
    start_idx: int
    end_idx: int
    
    @property
    def width(self): 
        return math.sqrt((self.x2 - self.x1)**2 + (self.y2 - self.y1)**2)
    
    @property
    def center(self): 
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)
    
    def in_range(self, other: "Gap", radius: float) -> bool:
        """Check if another gap's center is in range of this gap's center"""
        center1 = self.center
        center2 = other.center
        distance = math.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
        return distance <= radius
    
    def find_approach_points(self, dist_from_center: float) -> tuple[tuple[float, float], tuple[float, float]]:
        """
        Finds two points to approach the gap using circle intersection.
        
        Args:
            dist_from_center: desired distance from the gap center to approach points
        
        Returns:
            tuple of two points (x, y) for approaching the gap
        
        Raises:
            ValueError: if the circles do not intersect or dist_from_center is too small
        """
        # Coordinates of the gap start and end
        x1, y1 = self.x1, self.y1
        x2, y2 = self.x2, self.y2
        
        # Gap center
        center_x, center_y = self.center
        
        # Gap width (distance between points)
        width = self.width
        
        # Radius of the circles
        radius = width
        
        # Distance between the circle centers (equal to the width)
        d = width
        
        # Check if the circles intersect
        if d > 2 * radius:
            raise ValueError(f"The circles do not intersect: distance {d:.2f} > diameter {2*radius:.2f}")
        
        if d == 0:
            raise ValueError("The start and end points of the gap are the same")
        
        # Find the intersection points of the two circles
        # Algorithm: https://mathworld.wolfram.com/Circle-CircleIntersection.html
        
        # a - distance from the first circle center to the intersection line
        a = d / 2.0  # Since the radii are the same
        
        # h - distance from the line between the centers to the intersection points
        h_squared = radius**2 - a**2
        
        if h_squared < 0:
            raise ValueError(f"The circles do not intersect: h² = {h_squared:.2f} < 0")
        
        h = math.sqrt(h_squared)
        
        # Point on the line between the circle centers
        p2_x = x1 + a * (x2 - x1) / d
        p2_y = y1 + a * (y2 - y1) / d
        
        # Perpendicular vector
        perp_x = -(y2 - y1) / d
        perp_y = (x2 - x1) / d
        
        # Two intersection points
        intersection1_x = p2_x + h * perp_x
        intersection1_y = p2_y + h * perp_y
        
        intersection2_x = p2_x - h * perp_x
        intersection2_y = p2_y - h * perp_y
        
        # Now correct the distance from the gap center
        def adjust_point_distance(point_x: float, point_y: float) -> tuple[float, float]:
            """Corrects the distance of the point from the gap center"""
            # Vector from the gap center to the point
            vec_x = point_x - center_x
            vec_y = point_y - center_y
            
            # Vector length
            vec_length = math.sqrt(vec_x**2 + vec_y**2)
            
            if vec_length == 0:
                raise ValueError("The intersection point is the same as the gap center")
            
            # Normalized vector
            norm_x = vec_x / vec_length
            norm_y = vec_y / vec_length
            
            # New point at the desired distance
            new_x = center_x + norm_x * dist_from_center
            new_y = center_y + norm_y * dist_from_center
            
            return (new_x, new_y)
        
        # Correct both points
        point1 = adjust_point_distance(intersection1_x, intersection1_y)
        point2 = adjust_point_distance(intersection2_x, intersection2_y)
        
        return point1, point2


class Lidar(MavrosSensor):
    TOPIC = '/scan'
    msg_type = LaserScan

    def __init__(self, drone_name: str, node: Node):
        super().__init__(drone_name=drone_name, node=node)

    def get_angle_min(self) -> float:
        """Returns minimum angle in radians"""
        return self.data.angle_min
    
    def get_angle_max(self) -> float:
        """Returns maximum angle in radians"""
        return self.data.angle_max
    
    def get_angles(self) -> list[float]:
        """Returns angles for each range measurement"""
        return [self.data.angle_min + i * self.data.angle_increment 
                for i in range(len(self.data.ranges))]
    
    def get_scan_time(self) -> float:
        """Returns scan time in seconds"""
        return self.data.scan_time
    
    def get_range_min(self) -> float:
        """Returns minimum range in meters"""
        return self.data.range_min
    
    def get_range_max(self) -> float:
        """Returns maximum range in meters"""
        return self.data.range_max

    def get_ranges(self) -> list[float]:
        """Returns lidar ranges in meters"""
        return self.data.ranges
    
    def get_shifted_to_min_data(
            self, ranges: list[float], 
            angles: list[float]
        ) -> tuple[list[float], list[float]]:
        """Shifts lidar data to make minimum range value the first value"""
        if ranges is None:
            ranges = self.get_ranges()
        if angles is None:
            angles = self.get_angles()
        min_idx = ranges.index(min(ranges))
        shifted_ranges = ranges[min_idx:] + ranges[:min_idx]
        shifted_angles = angles[min_idx:] + angles[:min_idx]
        return shifted_ranges, shifted_angles
    
    def get_cartesian_points(self) -> list[tuple[float, float]]:
        """
        Converts polar scan (range, angle) to Cartesian (x, y) coordinates in the LiDAR frame.
        """
        return [(r * math.cos(theta), r * math.sin(theta)) for r, theta in zip(self.get_ranges(), self.get_angles())]
    
    def convert_to_cartesian(self, scan: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """Converts polar scan (range, angle) to Cartesian (x, y) coordinates"""
        return [(r * math.cos(theta), r * math.sin(theta)) for r, theta in scan]
    
    def find_gaps(
        self, ranges: list[float] = None, angles: list[float] = None,
        deep_threshold: float = 2.0, min_gap_width: float = 0.5, max_gap_width: float = 2.5
    ) -> list[Gap]:
        """Find doorway gaps in the lidar data"""
        if ranges is None:
            ranges = self.get_ranges()
        if angles is None:
            angles = self.get_angles()
        gaps = []
        i = 0
        while i < len(ranges) - 1:
            if ranges[i+1] - ranges[i] > deep_threshold:
                gap_start_idx = i
                j = i + 1
                while j < len(ranges) and ranges[j] > ranges[gap_start_idx] + deep_threshold:
                    j += 1
                if j < len(ranges):
                    # Boundaries of the gap
                    x1 = ranges[gap_start_idx] * math.cos(angles[gap_start_idx])
                    y1 = ranges[gap_start_idx] * math.sin(angles[gap_start_idx])
                    x2 = ranges[j] * math.cos(angles[j])
                    y2 = ranges[j] * math.sin(angles[j])
                    
                    gap = Gap(x1=x1, x2=x2, y1=y1, y2=y2, start_idx=gap_start_idx, end_idx=j)
                    
                    # Check both min and max width constraints
                    if min_gap_width <= gap.width <= max_gap_width:
                        gaps.append(gap)
                    i = j
                else:
                    i += 1
            else:
                i += 1
        return gaps

    def filter_by_degree(self, degree: int) -> list[tuple[float, float]]:
        """Filters lidar scan by angle in degrees"""
        result = []
        cur_int_deg = None
        data = list(zip(self.get_ranges(), self.get_angles()))
        for range, angle in data:
            int_deg = int(math.degrees(angle))
            if int_deg % degree == 0 and int_deg != cur_int_deg:
                result.append((range, angle))
                cur_int_deg = int(angle)
        return result
    
    def create_room_polygon(self,
            gaps: list[Gap],
            ranges: list[float] = None, 
            angles: list[float] = None, 
        ) -> Polygon:
        """Creates polygon for the room"""
        if ranges is None:
            ranges = self.get_ranges()
        if angles is None:
            angles = self.get_angles()
        xs = [d * math.cos(a) for d, a in zip(ranges, angles)]
        ys = [d * math.sin(a) for d, a in zip(ranges, angles)]
        room_points = []
        skip_until = -1
        for i in range(len(xs)):
            if i <= skip_until:
                continue
            gap_found = False
            for gap in gaps:
                if i == gap.start_idx:
                    # Adding virtual wall
                    room_points.append((xs[i], ys[i]))
                    room_points.append((xs[gap.end_idx], ys[gap.end_idx]))
                    skip_until = gap.end_idx
                    gap_found = True
                    break
            if not gap_found:
                room_points.append((xs[i], ys[i]))
        poly = Polygon(room_points)
        return poly.buffer(0) if not poly.is_valid else poly
    
    def boustrophedon_path(self,
                        poly: Polygon, 
                        step: float,
                        angle: float = 0.0, 
                        safety_margin: float = 1.0,
                        corner_radius: float = 0.3) -> LineString:
        """Generates boustrophedon path with safe corners"""
        # Applying safety margin from the walls
        safe_poly = poly.buffer(-safety_margin)
        if safe_poly.is_empty:
            print(f"Area too small for safety margin {safety_margin}m")
            return LineString()
        
        # Additional inner buffer for corner safety
        corner_safe_poly = poly.buffer(-(safety_margin + corner_radius))
        if corner_safe_poly.is_empty:
            corner_safe_poly = safe_poly
        
        # Rotating for alignment
        rotated = rotate(safe_poly, -angle, origin='centroid', use_radians=False)
        corner_rotated = rotate(corner_safe_poly, -angle, origin='centroid', use_radians=False)
        
        minx, miny, maxx, maxy = rotated.bounds
        
        # Creating scan lines
        path_points = []
        y = miny + step/2
        flip = False
        prev_end_point = None
        
        while y <= maxy - step/2:
            line = LineString([(minx - 1, y), (maxx + 1, y)])
            intersection = rotated.intersection(line)
            
            if not intersection.is_empty:
                if isinstance(intersection, LineString):
                    coords = list(intersection.coords)
                else:
                    # Handling multiple intersections
                    segments = [g for g in intersection.geoms if isinstance(g, LineString)]
                    segments.sort(key=lambda s: s.bounds[0], reverse=flip)
                    coords = []
                    for seg in segments:
                        coords.extend(list(seg.coords))
                
                if flip and coords:
                    coords.reverse()
                
                # Add safe corner transitions
                if prev_end_point and coords:
                    start_point = coords[0]
                    
                    # Check if direct line crosses outside safe zone
                    direct_line = LineString([prev_end_point, start_point])
                    if not corner_rotated.contains(direct_line):
                        # Add intermediate corner points for safe turn
                        corner_points = self._create_safe_corner(
                            prev_end_point, start_point, 
                            corner_rotated, corner_radius
                        )
                        path_points.extend(corner_points)
                    else:
                        # Direct connection is safe
                        path_points.append(start_point)
                
                # Add line points
                if coords:
                    if not path_points:  # First line
                        path_points.extend(coords)
                    else:
                        path_points.extend(coords[1:])  # Skip first point (already added)
                    
                    prev_end_point = coords[-1]
                
                flip = not flip
            
            y += step
        
        # Creating path and rotating back
        if len(path_points) > 1:
            path = LineString(path_points)
            return rotate(path, angle, origin=safe_poly.centroid, use_radians=False)
        
        return LineString()

    def _create_safe_corner(self, start: tuple, end: tuple, 
                            safe_poly: Polygon, radius: float) -> list:
        """Create safe corner transition points"""
        corner_points = []
        
        # Calculate corner position
        sx, sy = start
        ex, ey = end
        
        # Add intermediate point at safe distance from corner
        # Option 1: L-shaped turn
        if abs(ex - sx) > radius and abs(ey - sy) > radius:
            # Horizontal then vertical
            mid_point1 = (ex, sy)
            # Check if this point is safe
            if safe_poly.contains(Point(mid_point1)):
                corner_points.append(mid_point1)
            else:
                # Try vertical then horizontal
                mid_point2 = (sx, ey)
                if safe_poly.contains(Point(mid_point2)):
                    corner_points.append(mid_point2)
                else:
                    # Add both for smoother turn
                    offset_x = radius if ex > sx else -radius
                    offset_y = radius if ey > sy else -radius
                    corner_points.append((sx + offset_x, sy))
                    corner_points.append((sx + offset_x, sy + offset_y))
                    corner_points.append((ex, sy + offset_y))
        
        corner_points.append(end)
        return corner_points

    def perimeter_path(self,
                    poly: Polygon,
                    safety_margin: float = 1.0,
                    waypoint_spacing: float = 0.5,
                    clockwise: bool = True) -> LineString:
        """Generate path along room perimeter with safety margin"""
        # Create inner boundary at safe distance from walls
        safe_poly = poly.buffer(-safety_margin)
        if safe_poly.is_empty:
            print(f"Area too small for safety margin {safety_margin}m")
            return LineString()
        
        # Get exterior coordinates
        if isinstance(safe_poly, MultiPolygon):
            # Take largest polygon
            safe_poly = max(safe_poly.geoms, key=lambda p: p.area)
        
        coords = list(safe_poly.exterior.coords)
        
        # Remove duplicate closing point
        if coords[0] == coords[-1]:
            coords = coords[:-1]
        
        # Reverse if counterclockwise requested
        if not clockwise:
            coords.reverse()
        
        # Close the loop
        coords.append(coords[0])
        
        # Create path with interpolated points for smooth movement
        path_points = []
        for i in range(len(coords) - 1):
            p1 = coords[i]
            p2 = coords[i + 1]
            
            # Calculate distance between points
            dist = Point(p1).distance(Point(p2))
            
            if dist > waypoint_spacing:
                # Interpolate points
                num_points = int(dist / waypoint_spacing)
                for j in range(num_points):
                    t = j / num_points
                    x = p1[0] + (p2[0] - p1[0]) * t
                    y = p1[1] + (p2[1] - p1[1]) * t
                    path_points.append((x, y))
            else:
                path_points.append(p1)
        
        # Add last point
        if path_points:
            path_points.append(coords[-1])
        
        return LineString(path_points) if len(path_points) > 1 else LineString()

    # Updated get_room_data method
    def get_room_data(self,
                    waypoint_spacing: float = 0.5,
                    scan_height: float = 1.5,
                    distance_from_wall: float = 1,
                    hold_time_seconds: float = 1,
                    b_step: float = 0.8,
                    b_angle: float = 0.0,
        ) -> tuple[list[float], list[float], list[Gap], Polygon, LineString, list[WayPoint]]:
        """
        Generate room data with different path types
        path_type: "boustrophedon", "perimeter", "wall_midpoint"
        """
        # Get rid off inf or nan values
        ranges = np.asarray(self.get_ranges())
        angles = np.asarray(self.get_angles())
        if ranges.shape != angles.shape:
            n = min(len(ranges), len(angles))
            ranges = ranges[:n]
            angles = angles[:n]
        finite_mask = np.isfinite(ranges)
        if not finite_mask.all():
            ranges = ranges[finite_mask].tolist()
            angles = angles[finite_mask].tolist()
        else:
            ranges = ranges.tolist()
            angles = angles.tolist()
        # If nothing left after clearing data
        if len(ranges) == 0:
            gaps = []
            room_polygon = LineString()
            path = LineString()
            waypoints = []
            return ranges, angles, gaps, room_polygon, path, waypoints
        # If okay then process data
        ranges, angles = self.get_shifted_to_min_data(ranges=ranges, angles=angles)
        gaps = self.find_gaps(ranges, angles)
        room_polygon = self.create_room_polygon(gaps, ranges, angles)
        # Choose path generation method
        path = self.boustrophedon_path(
            room_polygon, b_step, b_angle, 
            safety_margin=distance_from_wall,
            corner_radius=0.3
        )
        waypoints = path_to_waypoints(
            path=path,
            waypoint_spacing=waypoint_spacing,
            scan_height=scan_height,
            hold_time_seconds=hold_time_seconds
        )
        return ranges, angles, gaps, room_polygon, path, waypoints
    
    def print_full_info(self):
        """Prints full lidar data"""
        self.logger.info('-' * 50)
        self.logger.info('LIDAR DATA')
        self.logger.info(str(self))
        self.logger.info('-' * 50)

    def visualize_once(
        self,
        distances: list[float] | None = None,
        angles: list[float] | None = None,
        gaps: list[Gap] | None = None,
        path: LineString | None = None,
        waypoints: list[WayPoint] | None = None,
    ):
        """
        Draws:
          - LiDAR point cloud
          - room polygon
          - door gaps
          - coverage path
          - start/finish
          - ALL waypoints (with labels)
          - drone origin
        """
        if distances is None:
            distances = self.get_ranges()
        if angles is None:
            angles = self.get_angles()
        if gaps is None:
            gaps = []
        if path is None:
            path = LineString()
        if waypoints is None:
            waypoints = []
        # initialize figure once
        if not hasattr(self, 'fig'):
            self.fig, self.ax = plt.subplots(figsize=(8, 8))
        self.ax.clear()
        # 1) LiDAR point cloud
        xs = [r * math.cos(a) for r, a in zip(distances, angles)]
        ys = [r * math.sin(a) for r, a in zip(distances, angles)]
        self.ax.scatter(xs, ys, c='lightgray', s=5, label='LiDAR scan')
        # 2) Room polygon
        room_poly = getattr(self, 'room_polygon', None)
        if room_poly is not None and not room_poly.is_empty:
            px, py = room_poly.exterior.xy
            self.ax.fill(px, py, alpha=0.1, color='gray', label='Room polygon')
            self.ax.plot(px, py, 'k-', linewidth=1)
        # 3) Door gaps
        for gap in gaps:
            cx, cy = gap.center
            self.ax.scatter(cx, cy, c='orange', s=100, marker='s',
                            edgecolors='red', linewidths=1.5)
        # 4) Coverage path
        if path is not None and not path.is_empty:
            path_x, path_y = path.xy
            self.ax.plot(path_x, path_y, 'r-', linewidth=2, label='Coverage path')
            self.ax.scatter(path_x[0], path_y[0], c='green', s=80, marker='o', label='Start')
            self.ax.scatter(path_x[-1], path_y[-1], c='red', s=80, marker='x', label='Finish')
        # 5) ALL waypoints
        for idx, wp in enumerate(waypoints):
            self.ax.scatter(wp.x, wp.y, c='lime', s=40, marker='.', label='_nolegend_')
            self.ax.text(wp.x, wp.y, f'WP{idx}', fontsize=6,
                         ha='right', va='bottom')
        # 6) Drone origin
        self.ax.scatter(0, 0, c='blue', s=120, marker='^', label='Drone')
        # finalize
        self.ax.set_aspect('equal', 'box')
        self.ax.grid(alpha=0.3)
        self.ax.set_xlabel('X (m)')
        self.ax.set_ylabel('Y (m)')
        self.ax.set_title('LiDAR Room Map & Coverage Path')
        self.ax.legend(loc='upper right', fontsize=8)
        plt.show()


    def visualize(
        self,
        distances: list[float] | None = None,
        angles: list[float] | None = None,
        gaps: list[Gap] | None = None,
        path: LineString | None = None,
        waypoints: list[WayPoint] | None = None,
    ):
        """
        Draws:
          - LiDAR point cloud
          - room polygon
          - door gaps
          - coverage path
          - start/finish
          - ALL waypoints (with labels)
          - drone origin
        """
        if distances is None:
            distances = self.get_ranges()
        if angles is None:
            angles = self.get_angles()
        if gaps is None:
            gaps = []
        if path is None:
            path = LineString()
        if waypoints is None:
            waypoints = []
        # initialize figure once
        if not hasattr(self, 'fig'):
            plt.ion()
            self.fig, self.ax = plt.subplots(figsize=(8, 8))
        self.ax.clear()
        # 1) LiDAR point cloud
        xs = [r * math.cos(a) for r, a in zip(distances, angles)]
        ys = [r * math.sin(a) for r, a in zip(distances, angles)]
        self.ax.scatter(xs, ys, c='lightgray', s=5, label='LiDAR scan')
        # 2) Room polygon
        room_poly = getattr(self, 'room_polygon', None)
        if room_poly is not None and not room_poly.is_empty:
            px, py = room_poly.exterior.xy
            self.ax.fill(px, py, alpha=0.1, color='gray', label='Room polygon')
            self.ax.plot(px, py, 'k-', linewidth=1)
        # 3) Door gaps
        for gap in gaps:
            cx, cy = gap.center
            self.ax.scatter(cx, cy, c='orange', s=100, marker='s',
                            edgecolors='red', linewidths=1.5)
        # 4) Coverage path
        if path is not None and not path.is_empty:
            path_x, path_y = path.xy
            self.ax.plot(path_x, path_y, 'r-', linewidth=2, label='Coverage path')
            self.ax.scatter(path_x[0], path_y[0], c='green', s=80, marker='o', label='Start')
            self.ax.scatter(path_x[-1], path_y[-1], c='red', s=80, marker='x', label='Finish')
        # 5) ALL waypoints
        for idx, wp in enumerate(waypoints):
            self.ax.scatter(wp.x, wp.y, c='lime', s=40, marker='.', label='_nolegend_')
            self.ax.text(wp.x, wp.y, f'WP{idx}', fontsize=6,
                         ha='right', va='bottom')
        # 6) Drone origin
        self.ax.scatter(0, 0, c='blue', s=120, marker='^', label='Drone')
        # finalize
        self.ax.set_aspect('equal', 'box')
        self.ax.grid(alpha=0.3)
        self.ax.set_xlabel('X (m)')
        self.ax.set_ylabel('Y (m)')
        self.ax.set_title('LiDAR Room Map & Coverage Path')
        self.ax.legend(loc='upper right', fontsize=8)
        plt.pause(0.001)

    def __str__(self) -> str:
        """Returns lidar data in readable format"""
        angle_min = self.get_angle_min()
        angle_max = self.get_angle_max()
        scan_time = self.get_scan_time()
        range_min = self.get_range_min()
        range_max = self.get_range_max()
        return f'Angle Min: {angle_min:.2f}\n' \
               f'Angle Max: {angle_max:.2f}\n' \
               f'Scan Time: {scan_time:.2f}\n' \
               f'Range Min: {range_min:.2f}\n' \
               f'Range Max: {range_max:.2f}'
    
    def subscribe_callback(self, data: LaserScan):
        self.data = data
        # room_data = self.get_room_data()
        # if room_data:
        #     ranges, angles, gaps, _, path, waypoints = room_data
        #     self.visualize(distances=ranges, angles=angles, gaps=gaps, path=path, waypoints=waypoints)

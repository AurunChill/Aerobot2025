#!/usr/bin/env python3

"""LiDAR processing and path planning helpers.

Provides a LaserScan subscriber wrapper that detects doorway gaps,
builds a room polygon with virtual walls, and generates coverage and
perimeter paths. The class integrates with a Visualizer and converts
paths to waypoints via external utilities.
"""

from   dataclasses import dataclass
import math

import numpy as np
from   typing import Optional, Any
from   rclpy.node import Node
from   sensor_msgs.msg import LaserScan
from   shapely.affinity import rotate
from   shapely.geometry import Polygon, LineString, MultiPolygon, Point

from   aerobot_qr_search.mavros_sensors import MavrosSensor
from   aerobot_qr_search.visualizer import Visualizer
from   aerobot_qr_search.waypoints import WayPoint, path_to_waypoints


@dataclass
class Gap:
    """Represents a detected gap (for example a doorway) from a LiDAR scan.

    The gap is defined by two boundary points in XY and the corresponding
    start/end indices in the scan.

    Attributes:
        x1 (float): X coordinate of the first boundary point.
        y1 (float): Y coordinate of the first boundary point.
        x2 (float): X coordinate of the second boundary point.
        y2 (float): Y coordinate of the second boundary point.
        start_idx (int): Scan index of the first boundary.
        end_idx (int): Scan index of the second boundary.
    """
    x1: float
    y1: float
    x2: float
    y2: float
    start_idx: int
    end_idx: int

    @property
    def width(self) -> float:
        """Return the Euclidean distance between the two boundary points."""
        return math.sqrt((self.x2 - self.x1) ** 2 + (self.y2 - self.y1) ** 2)

    @property
    def center(self) -> tuple:
        """Return the gap center as (x, y)."""
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def in_range(self, other: "Gap", radius: float) -> bool:
        """Check if another gap's center is within the specified radius.

        Args:
            other (Gap): The other gap to compare.
            radius (float): Maximum allowed center-to-center distance.

        Returns:
            bool: True if the other gap center is within radius, False otherwise.
        """
        c1 = self.center
        c2 = other.center
        dist = math.sqrt((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2)
        return dist <= radius

    def find_approach_points(self, dist_from_center: float) -> tuple:
        """Find two approach points at a fixed distance from the gap center.

        The method computes circle-circle intersection from the gap endpoints
        and projects the intersection points to the required distance from
        the gap center.

        Args:
            dist_from_center (float): Desired radial distance from the gap center.

        Returns:
            tuple: Two (x, y) points to be used as approach positions.

        Raises:
            ValueError: If geometry is degenerate or circles do not intersect.
        """
        x1, y1 = self.x1, self.y1
        x2, y2 = self.x2, self.y2
        center_x, center_y = self.center
        width = self.width

        radius = width
        d = width

        if d > 2 * radius:
            raise ValueError(f"The circles do not intersect: distance {d:.2f} > diameter {2*radius:.2f}")
        if d == 0:
            raise ValueError("The start and end points of the gap are the same")

        a = d / 2.0
        h_squared = radius ** 2 - a ** 2
        if h_squared < 0:
            raise ValueError(f"The circles do not intersect: h² = {h_squared:.2f} < 0")
        h = math.sqrt(h_squared)

        p2_x = x1 + a * (x2 - x1) / d
        p2_y = y1 + a * (y2 - y1) / d

        perp_x = -(y2 - y1) / d
        perp_y = (x2 - x1) / d

        i1_x = p2_x + h * perp_x
        i1_y = p2_y + h * perp_y
        i2_x = p2_x - h * perp_x
        i2_y = p2_y - h * perp_y

        def adjust_point_distance(point_x: float, point_y: float) -> tuple:
            """Project a point to the required `dist_from_center` from gap center."""
            vx = point_x - center_x
            vy = point_y - center_y
            length = math.sqrt(vx * vx + vy * vy)
            if length == 0:
                raise ValueError("The intersection point is the same as the gap center")
            nx = vx / length
            ny = vy / length
            return (center_x + nx * dist_from_center, center_y + ny * dist_from_center)

        p1 = adjust_point_distance(i1_x, i1_y)
        p2 = adjust_point_distance(i2_x, i2_y)
        return p1, p2


class Lidar(MavrosSensor):
    """LiDAR / LaserScan wrapper for gap detection and path planning.

    The class subscribes to the LaserScan topic and provides methods to
    preprocess the scan, detect gaps, build a room polygon (with virtual
    walls across gaps), and generate boustrophedon or perimeter paths.
    Optionally it can update a Visualizer with the produced data.
    """
    TOPIC = '/scan'
    msg_type = LaserScan

    def __init__(self, drone_name: str, node: Node, visualizer: Optional[Any] = None) -> None:
        """Create LiDAR wrapper.

        Args:
            drone_name (str): Topic namespace/prefix for the drone.
            node (rclpy.node.Node): ROS node used to create subscription and logging.
            visualizer (Visualizer|None): Optional visualizer instance.
        """
        super().__init__(drone_name=drone_name, node=node)
        self.visualizer: Visualizer = visualizer
        self.room_polygon = None

    def get_angle_min(self) -> float:
        """Return the smallest scan angle in radians."""
        return self.data.angle_min

    def get_angle_max(self) -> float:
        """Return the largest scan angle in radians."""
        return self.data.angle_max

    def get_angles(self) -> list:
        """Return angle for each range sample.

        Returns:
            list: Angles in radians corresponding to each range measurement.
        """
        return [self.data.angle_min + i * self.data.angle_increment for i in range(len(self.data.ranges))]

    def get_scan_time(self) -> float:
        """Return the LaserScan scan_time (seconds)."""
        return self.data.scan_time

    def get_range_min(self) -> float:
        """Return minimum measurable range in meters."""
        return self.data.range_min

    def get_range_max(self) -> float:
        """Return maximum measurable range in meters."""
        return self.data.range_max

    def get_ranges(self) -> list:
        """Return raw ranges list from the LaserScan message."""
        return self.data.ranges

    def get_shifted_to_min_data(self, ranges: list, angles: list) -> tuple:
        """Rotate the scan so that the minimum distance sample becomes the first element.

        Args:
            ranges (list): List of range values.
            angles (list): List of corresponding angles.

        Returns:
            tuple: (shifted_ranges, shifted_angles) where the minimal range is first.
        """
        if ranges is None:
            ranges = self.get_ranges()
        if angles is None:
            angles = self.get_angles()
        min_idx = ranges.index(min(ranges))
        shifted_ranges = ranges[min_idx:] + ranges[:min_idx]
        shifted_angles = angles[min_idx:] + angles[:min_idx]
        return shifted_ranges, shifted_angles

    def find_gaps(self, ranges: list = None, angles: list = None,
                deep_threshold: float = 2.0, min_gap_width: float = 0.5, 
                max_gap_width: float = 2.5) -> list:
        """Detect doorway-like gaps in LiDAR scan data.
            Identifies gaps (doorways, passages) by finding sudden jumps in range 
            measurements. A gap is detected when the distance increases by more than 
            deep_threshold between consecutive scan points, indicating an opening.
            
            Args:
                ranges (list, optional): List of range measurements in meters.
                angles (list, optional): List of angles in radians corresponding to each range measurement.
                deep_threshold (float, optional): Minimum distance jump in meters
                min_gap_width (float, optional): Minimum physical width of gap
                max_gap_width (float, optional): Maximum physical width of gap
            Returns:
                list[Gap]: List of detected Gap objects, each containing:
                    - x1, y1: Cartesian coordinates of gap start point
                    - x2, y2: Cartesian coordinates of gap end point  
                    - start_idx, end_idx: Indices in scan data
                    - width: Physical width of the gap
                    - center: Center point of the gap
        """
        if ranges is None:
            ranges = self.get_ranges()
        if angles is None:
            angles = self.get_angles()
        
        gaps = []
        i = 0
        
        while i < len(ranges) - 1:
            if ranges[i + 1] - ranges[i] > deep_threshold:
                gap_start_idx = i
                j = i + 1
                
                while j < len(ranges) and ranges[j] > ranges[gap_start_idx] + deep_threshold:
                    j += 1
                    
                if j < len(ranges):
                    x1 = ranges[gap_start_idx] * math.cos(angles[gap_start_idx])
                    y1 = ranges[gap_start_idx] * math.sin(angles[gap_start_idx])
                    x2 = ranges[j] * math.cos(angles[j])
                    y2 = ranges[j] * math.sin(angles[j])
                    
                    gap = Gap(x1=x1, y1=y1, x2=x2, y2=y2, 
                            start_idx=gap_start_idx, end_idx=j)
                    
                    if min_gap_width <= gap.width <= max_gap_width:
                        gaps.append(gap)
                    i = j
                else:
                    i += 1
            else:
                i += 1
        
        return gaps

    def filter_by_degree(self, degree: int) -> list:
        """Return scan samples sampled per `degree` integer bins.

        Args:
            degree (int): Degree step (e.g. 10 returns one sample per 10°).

        Returns:
            list: Sampled (range, angle) tuples.
        """
        result = []
        cur_int_deg = None
        data = list(zip(self.get_ranges(), self.get_angles()))
        for range_val, angle in data:
            int_deg = int(math.degrees(angle))
            if int_deg % degree == 0 and int_deg != cur_int_deg:
                result.append((range_val, angle))
                cur_int_deg = int(angle)
        return result

    def create_room_polygon(self, gaps: list, ranges: list = None, angles: list = None) -> Polygon:
        """Build a polygon for the room, inserting virtual walls over gaps.

        Args:
            gaps (list): Detected Gap objects.
            ranges (list|None): Ranges to use (defaults to current scan).
            angles (list|None): Angles to use (defaults to current scan).

        Returns:
            shapely.geometry.Polygon: Polygon representing the closed room boundary.
        """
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
                    room_points.append((xs[i], ys[i]))
                    room_points.append((xs[gap.end_idx], ys[gap.end_idx]))
                    skip_until = gap.end_idx
                    gap_found = True
                    break
            if not gap_found:
                room_points.append((xs[i], ys[i]))
        poly = Polygon(room_points)
        return poly.buffer(0) if not poly.is_valid else poly

    def boustrophedon_path(self, poly: Polygon, step: float, angle: float = 0.0,
                           safety_margin: float = 1.0, corner_radius: float = 0.3) -> LineString:
        """Generate boustrophedon coverage path inside polygon.

        The generated path respects a safety margin and inserts safe corner
        transitions when direct straight connections would leave the safe area.

        Args:
            poly (Polygon): The room polygon.
            step (float): Sweep step between adjacent boustrophedon lines.
            angle (float): Rotation angle (degrees) used to align sweeps.
            safety_margin (float): Safety margin from walls (meters).
            corner_radius (float): Corner safety radius (meters).

        Returns:
            LineString: Path made of connected line segments (may be empty).
        """
        safe_poly = poly.buffer(-safety_margin)
        if safe_poly.is_empty:
            print(f"Area too small for safety margin {safety_margin}m")
            return LineString()

        corner_safe_poly = poly.buffer(-(safety_margin + corner_radius))
        if corner_safe_poly.is_empty:
            corner_safe_poly = safe_poly

        rotated = rotate(safe_poly, -angle, origin='centroid', use_radians=False)
        corner_rotated = rotate(corner_safe_poly, -angle, origin='centroid', use_radians=False)
        minx, miny, maxx, maxy = rotated.bounds

        path_points = []
        y = miny + step / 2.0
        flip = False
        prev_end_point = None

        while y <= maxy - step / 2.0:
            line = LineString([(minx - 1, y), (maxx + 1, y)])
            intersection = rotated.intersection(line)

            if not intersection.is_empty:
                if isinstance(intersection, LineString):
                    coords = list(intersection.coords)
                else:
                    segments = [g for g in intersection.geoms if isinstance(g, LineString)]
                    segments.sort(key=lambda s: s.bounds[0], reverse=flip)
                    coords = []
                    for seg in segments:
                        coords.extend(list(seg.coords))

                if flip and coords:
                    coords.reverse()

                if prev_end_point and coords:
                    start_point = coords[0]
                    direct_line = LineString([prev_end_point, start_point])
                    if not corner_rotated.contains(direct_line):
                        corner_points = self._create_safe_corner(prev_end_point, start_point, corner_rotated, corner_radius)
                        path_points.extend(corner_points)
                    else:
                        path_points.append(start_point)

                if coords:
                    if not path_points:
                        path_points.extend(coords)
                    else:
                        path_points.extend(coords[1:])
                    prev_end_point = coords[-1]

                flip = not flip

            y += step

        if len(path_points) > 1:
            path = LineString(path_points)
            return rotate(path, angle, origin=safe_poly.centroid, use_radians=False)

        return LineString()

    def _create_safe_corner(self, start: tuple, end: tuple, safe_poly: Polygon, radius: float) -> list:
        """Create intermediate points for a safe corner transition.

        Args:
            start (tuple): Start point (x, y).
            end (tuple): End point (x, y).
            safe_poly (Polygon): Polygon representing corner-safe area.
            radius (float): Desired corner radius.

        Returns:
            list: Ordered intermediate points including the end point.
        """
        corner_points = []
        sx, sy = start
        ex, ey = end

        if abs(ex - sx) > radius and abs(ey - sy) > radius:
            mid_point1 = (ex, sy)
            if safe_poly.contains(Point(mid_point1)):
                corner_points.append(mid_point1)
            else:
                mid_point2 = (sx, ey)
                if safe_poly.contains(Point(mid_point2)):
                    corner_points.append(mid_point2)
                else:
                    offset_x = radius if ex > sx else -radius
                    offset_y = radius if ey > sy else -radius
                    corner_points.append((sx + offset_x, sy))
                    corner_points.append((sx + offset_x, sy + offset_y))
                    corner_points.append((ex, sy + offset_y))

        corner_points.append(end)
        return corner_points

    def perimeter_path(self, poly: Polygon, safety_margin: float = 1.0,
                       waypoint_spacing: float = 0.5, clockwise: bool = True) -> LineString:
        """Generate an inner-perimeter path along polygon exterior.

        Args:
            poly (Polygon): Room polygon.
            safety_margin (float): Safety margin from walls (meters).
            waypoint_spacing (float): Desired waypoint spacing (meters).
            clockwise (bool): Travel direction; True = clockwise.

        Returns:
            LineString: Perimeter path as a connected polyline.
        """
        safe_poly = poly.buffer(-safety_margin)
        if safe_poly.is_empty:
            print(f"Area too small for safety margin {safety_margin}m")
            return LineString()

        if isinstance(safe_poly, MultiPolygon):
            safe_poly = max(safe_poly.geoms, key=lambda p: p.area)

        coords = list(safe_poly.exterior.coords)
        if coords and coords[0] == coords[-1]:
            coords = coords[:-1]

        if not clockwise:
            coords.reverse()

        coords.append(coords[0])
        path_points = []

        for i in range(len(coords) - 1):
            p1 = coords[i]
            p2 = coords[i + 1]
            dist = Point(p1).distance(Point(p2))

            if dist > waypoint_spacing:
                num_points = int(dist / waypoint_spacing)
                for j in range(num_points):
                    t = j / num_points
                    x = p1[0] + (p2[0] - p1[0]) * t
                    y = p1[1] + (p2[1] - p1[1]) * t
                    path_points.append((x, y))
            else:
                path_points.append(p1)

        if path_points:
            path_points.append(coords[-1])

        return LineString(path_points) if len(path_points) > 1 else LineString()

    def get_room_data(self, waypoint_spacing: float = 0.5, scan_height: float = 1.5,
                      distance_from_wall: float = 1, hold_time_seconds: float = 1,
                      b_step: float = 0.8, b_angle: float = 0.0
        ) -> tuple[list[float], list[float], list[Gap], Polygon, LineString, list[WayPoint]]:
        """Process the current scan and produce room geometry, path, and waypoints.

        Args:
            waypoint_spacing (float): Spacing between produced waypoints (m).
            scan_height (float): Height for scanning waypoints (m).
            distance_from_wall (float): Safety margin from walls (m).
            hold_time_seconds (float): Hold time at each waypoint (s).
            b_step (float): Boustrophedon sweep step (m).
            b_angle (float): Boustrophedon rotation angle (deg).

        Returns:
            tuple: (ranges, angles, gaps, room_polygon, path, waypoints)
        """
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

        if len(ranges) == 0:
            gaps = []
            room_polygon = LineString()
            path = LineString()
            waypoints = []
            return ranges, angles, gaps, room_polygon, path, waypoints

        ranges, angles = self.get_shifted_to_min_data(ranges=ranges, angles=angles)
        gaps = self.find_gaps(
            ranges, angles, 
            deep_threshold=0.8,    
            min_gap_width=0.3,   
            max_gap_width=3.0        
        )

        room_polygon = self.create_room_polygon(gaps, ranges, angles)
        self.room_polygon = room_polygon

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

        if self.visualizer:
            self.visualizer.update_lidar(ranges, angles, gaps, room_polygon, path, waypoints)

        return ranges, angles, gaps, room_polygon, path, waypoints

    def print_full_info(self) -> None:
        """Log a readable dump of the latest LiDAR metadata and stats."""
        self.logger.info('-' * 50)
        self.logger.info('LIDAR DATA')
        self.logger.info(str(self))
        self.logger.info('-' * 50)

    def __str__(self) -> str:
        """Return a brief summary of the last scan parameters."""
        angle_min = self.get_angle_min()
        angle_max = self.get_angle_max()
        scan_time = self.get_scan_time()
        range_min = self.get_range_min()
        range_max = self.get_range_max()
        return (f'Angle Min: {angle_min:.2f}\n'
                f'Angle Max: {angle_max:.2f}\n'
                f'Scan Time: {scan_time:.2f}\n'
                f'Range Min: {range_min:.2f}\n'
                f'Range Max: {range_max:.2f}')

    def subscribe_callback(self, data: LaserScan) -> None:
        """Store the most recent LaserScan message."""
        self.data = data

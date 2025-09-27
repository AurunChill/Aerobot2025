#!/usr/bin/env python3

"""LiDAR processing and path planning helpers.

Provides a LaserScan subscriber wrapper that detects doorway gaps,
builds a room polygon with virtual walls, and generates coverage and
perimeter paths. The class integrates with a Visualizer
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

    def filtrate_find_gaps(self, ranges: list = None, angles: list = None,
                    start_thresh: float = 0.8,
                    min_gap_width: float = 0.3, max_gap_width: float = 3.0) -> tuple:
        """
        Detect candidate gaps using a Manhattan-distance heuristic with improved wall alignment.

        Args:
            ranges (list, optional): List of range measurements (meters)
            angles (list, optional): List of angles in radians corresponding to each range measurement
            start_thresh (float, optional): Manhattan-distance threshold used to detect discontinuities (acts as gap_diff)
            min_gap_width (float, optional): Minimum allowed gap width (meters).
            max_gap_width (float, optional): Maximum allowed gap width (meters).

        Returns:
            tuple: (filtered_ranges, filtered_angles, gaps)
                filtered_ranges (list): The input ranges with points inside detected gaps removed.
                filtered_angles (list): Corresponding angles for filtered_ranges.
                gaps (list[Gap]): List of candidate Gap objects detected.
        """
        # Fallback to sensor data if not provided
        if ranges is None:
            ranges = self.get_ranges()
        if angles is None:
            angles = self.get_angles()

        gap_diff = start_thresh

        # Convert to Cartesian coordinates for distance calculations
        x_coords = [r * math.cos(a) for r, a in zip(ranges, angles)]
        y_coords = [r * math.sin(a) for r, a in zip(ranges, angles)]

        # Prepare outputs
        filtered_ranges = []
        filtered_angles = []
        gaps = []

        # Queue for candidate gap starts and their indices
        gap_queue = []
        gap_indices_queue = []

        # Set of scan indices that belong to the interior of accepted gaps
        skip_points = set()

        i = 0
        n = len(x_coords)
        
        # Main scan loop: examine consecutive point jumps
        while i < n - 1:
            # Manhattan distance between adjacent Cartesian samples
            manhattan_dist = abs(x_coords[i] - x_coords[i + 1]) + abs(y_coords[i] - y_coords[i + 1])

            # Potential gap start: large jump AND range increases
            if manhattan_dist > gap_diff and ranges[i] < ranges[i + 1]:
                # Refine the start point by checking wall direction
                refined_start_idx = self._refine_gap_boundary(i, x_coords, y_coords, ranges, direction='start')
                gap_queue.append((x_coords[refined_start_idx], y_coords[refined_start_idx]))
                gap_indices_queue.append(refined_start_idx)

            # Potential gap end: large jump AND range decreases
            elif manhattan_dist > gap_diff and ranges[i] > ranges[i + 1]:
                for j, gap_start in enumerate(gap_queue):
                    gap_start_idx = gap_indices_queue[j]
                    gap_end_idx = i + 1
                    
                    # Refine the end point by checking wall direction
                    refined_end_idx = self._refine_gap_boundary(gap_end_idx, x_coords, y_coords, ranges, direction='end')
                    gap_end_idx = refined_end_idx

                    # Euclidean width between candidate boundary points
                    gx = x_coords[gap_end_idx]
                    gy = y_coords[gap_end_idx]
                    gap_width = math.hypot(gap_start[0] - gx, gap_start[1] - gy)

                    # Accept only gaps within specified width bounds
                    if not (min_gap_width <= gap_width <= max_gap_width):
                        continue

                    # Create Gap object using refined boundary coordinates and indices
                    gap = Gap(x1=gap_start[0], y1=gap_start[1],
                            x2=gx, y2=gy,
                            start_idx=gap_start_idx, end_idx=gap_end_idx)
                    gaps.append(gap)

                    # Mark interior scan indices for removal from filtered output
                    for k in range(gap_start_idx + 1, gap_end_idx):
                        skip_points.add(k)

                    # Remove used starts up to and including this matched start
                    while len(gap_queue) > j:
                        gap_queue.pop()
                        gap_indices_queue.pop()
                    break

            i += 1

        # Build filtered output: exclude indices inside gaps
        for idx in range(len(ranges)):
            if idx not in skip_points:
                filtered_ranges.append(ranges[idx])
                filtered_angles.append(angles[idx])

        return filtered_ranges, filtered_angles, gaps

    def _refine_gap_boundary(self, initial_idx: int, x_coords: list, y_coords: list, 
                            ranges: list, direction: str, window_size: int = 5) -> int:
        """
        Refine gap boundary point by analyzing local wall direction.
        
        Args:
            initial_idx: Initial candidate boundary index
            x_coords: List of x coordinates
            y_coords: List of y coordinates  
            ranges: List of range values
            direction: 'start' or 'end' indicating which boundary we're refining
            window_size: Number of points to analyze for wall direction
            
        Returns:
            Refined boundary index that better aligns with wall direction
        """
        n = len(ranges)
        
        # Determine analysis window based on direction
        if direction == 'start':
            # For start point, look backwards to find wall direction
            start_idx = max(0, initial_idx - window_size)
            end_idx = initial_idx
            points_to_analyze = list(range(start_idx, end_idx + 1))
        else:  # direction == 'end'
            # For end point, look forwards to find wall direction
            start_idx = initial_idx
            end_idx = min(n - 1, initial_idx + window_size)
            points_to_analyze = list(range(start_idx, end_idx + 1))
        
        # Filter out invalid points (infinite ranges, etc.)
        valid_points = []
        for idx in points_to_analyze:
            if (0 < idx < n and 
                math.isfinite(ranges[idx]) and 
                ranges[idx] > 0.1 and ranges[idx] < 50.0):  # reasonable range bounds
                valid_points.append(idx)
        
        if len(valid_points) < 3:
            return initial_idx  # Not enough points for reliable analysis
        
        # Calculate wall direction using linear regression on local points
        try:
            # Extract coordinates of valid points
            x_vals = [x_coords[i] for i in valid_points]
            y_vals = [y_coords[i] for i in valid_points]
            
            # Perform linear regression to find wall direction
            wall_angle = self._calculate_wall_direction(x_vals, y_vals)
            
            # Find point that best aligns with wall direction
            best_idx = self._find_best_aligned_point(valid_points, x_coords, y_coords, 
                                                wall_angle, direction)
            return best_idx
            
        except (ValueError, ZeroDivisionError):
            return initial_idx  # Fallback to original index if calculation fails

    def _calculate_wall_direction(self, x_vals: list, y_vals: list) -> float:
        """
        Calculate wall direction using linear regression.
        
        Returns:
            Angle of wall direction in radians
        """
        n = len(x_vals)
        if n < 2:
            return 0.0
        
        # Calculate linear regression
        sum_x = sum(x_vals)
        sum_y = sum(y_vals)
        sum_xy = sum(x * y for x, y in zip(x_vals, y_vals))
        sum_x2 = sum(x * x for x in x_vals)
        
        denominator = n * sum_x2 - sum_x * sum_x
        if abs(denominator) < 1e-10:
            return math.atan2(y_vals[-1] - y_vals[0], x_vals[-1] - x_vals[0])
        
        # Calculate slope
        slope = (n * sum_xy - sum_x * sum_y) / denominator
        
        return math.atan(slope)

    def _find_best_aligned_point(self, candidate_indices: list, x_coords: list, 
                            y_coords: list, wall_angle: float, direction: str) -> int:
        """
        Find the point that best aligns with the detected wall direction.
        
        Args:
            candidate_indices: List of candidate indices to evaluate
            x_coords: List of x coordinates
            y_coords: List of y coordinates
            wall_angle: Detected wall angle in radians
            direction: 'start' or 'end'
        
        Returns:
            Index of best aligned point
        """
        if len(candidate_indices) == 0:
            return candidate_indices[0] if candidate_indices else 0
        
        # Calculate expected perpendicular direction (normal to wall)
        perpendicular_angle = wall_angle + math.pi / 2
        
        # For each candidate point, calculate how well it aligns with expected wall position
        best_score = float('inf')
        best_idx = candidate_indices[0]
        
        # Use the median point as reference
        ref_idx = candidate_indices[len(candidate_indices) // 2]
        ref_x, ref_y = x_coords[ref_idx], y_coords[ref_idx]
        
        for idx in candidate_indices:
            x, y = x_coords[idx], y_coords[idx]
            
            # Calculate vector from reference point to current point
            dx = x - ref_x
            dy = y - ref_y
            
            # Calculate expected position based on wall direction
            if abs(dx) > 1e-10 or abs(dy) > 1e-10:
                # Project vector onto wall direction
                current_angle = math.atan2(dy, dx)
                angle_diff = abs(current_angle - wall_angle)
                
                # Normalize angle difference to [0, pi/2]
                angle_diff = min(angle_diff, math.pi - angle_diff)
                
                # Score based on alignment with wall (lower is better)
                score = angle_diff
                
                if score < best_score:
                    best_score = score
                    best_idx = idx
        
        return best_idx


    def filtrate_gaps(self, filtered_ranges: list, filtered_angles: list, gaps: list) -> list:
        """
        Post-filter candidate gaps by checking for nearby wall points at gap ends.

        Args:
            filtered_ranges (list): Range measurements after gap interiors have been removed 
            filtered_angles (list): Angles corresponding to filtered_ranges.
            gaps (list[Gap]): Candidate Gap objects to validate.

        Returns:
            list[Gap]: Subset of `gaps` that passed the endpoint proximity check.

        Note:
            This method requires already filtered scan data.
        """
        radius = 0.1  # fixed endpoint neighborhood radius (meters)

        # If there are no candidate gaps, return immediately
        if not gaps:
            try:
                self.logger.info("[filtrate_gaps] No candidate gaps -> returning empty list.")
            except Exception:
                print("[filtrate_gaps] No candidate gaps -> returning empty list.")
            return []

        # Convert filtered scan to numpy arrays and compute Cartesian coordinates
        fr = np.asarray(filtered_ranges, dtype=float)
        fa = np.asarray(filtered_angles, dtype=float)

        valid_mask = np.isfinite(fr) & (fr > 0)
        if not np.any(valid_mask):
            try:
                self.logger.info("[filtrate_gaps] No valid filtered points (inf/nan/<=0).")
            except Exception:
                print("[filtrate_gaps] No valid filtered points (inf/nan/<=0).")
            return []

        x_all = fr[valid_mask] * np.cos(fa[valid_mask])
        y_all = fr[valid_mask] * np.sin(fa[valid_mask])

        # Indices of valid points in the original filtered arrays (useful for logging)
        valid_indices = np.nonzero(valid_mask)[0]

        kept = []
        try:
            logf = self.logger.info
        except Exception:
            logf = print

        # logf(f"[filtrate_gaps] Checking {len(gaps)} candidate gaps for nearby wall points (radius={radius} m).")
        for gi, g in enumerate(gaps):
            # Endpoint coordinates
            x1, y1 = g.x1, g.y1
            x2, y2 = g.x2, g.y2

            # Distances from all filtered points to each endpoint
            d1 = np.hypot(x_all - x1, y_all - y1)
            d2 = np.hypot(x_all - x2, y_all - y2)

            # Determine whether each endpoint has at least one nearby point
            has_near_p1 = np.any(d1 <= radius)
            has_near_p2 = np.any(d2 <= radius)

            # Indices of points that hit each endpoint neighborhood (for logging)
            idxs_p1 = valid_indices[d1 <= radius].tolist()
            idxs_p2 = valid_indices[d2 <= radius].tolist()

            if has_near_p1 and has_near_p2:
                kept.append(g)
                # logf(f"  GAP #{gi+1} ACCEPTED: indices[{g.start_idx}:{g.end_idx}], width={g.width:.3f} m, "
                    # f"p1_hits={len(idxs_p1)}, p2_hits={len(idxs_p2)}")
            else:
                reason_parts = []
                if not has_near_p1:
                    reason_parts.append("no pts near p1")
                if not has_near_p2:
                    reason_parts.append("no pts near p2")
                reason = ", ".join(reason_parts)
                # logf(f"  GAP #{gi+1} REJECTED: indices[{g.start_idx}:{g.end_idx}], width={g.width:.3f} m -> {reason}")

        logf(f"[filtrate_gaps] Result: accepted {len(kept)} out of {len(gaps)} candidate gaps.")
        return kept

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

    def create_room_polygon(self, ranges: list = None, angles: list = None) -> Polygon:
        """Build a polygon for the room from filtered LiDAR points.
        
        Args:
            ranges (list|None): Filtered range measurements (gap regions already removed).
            angles (list|None): Filtered angles corresponding to ranges.
        
        Returns:
            shapely.geometry.Polygon: Polygon representing the closed room boundary
                with virtual walls across gaps.
        
        Note:
            This method expects pre-filtered data from filtrate_find_gaps().
            Gap regions should already be removed, leaving only boundary points.
        """
        if ranges is None:
            ranges = self.get_ranges()
        if angles is None:
            angles = self.get_angles()
        
        # Convert to Cartesian coordinates
        xs = [r * math.cos(a) for r, a in zip(ranges, angles)]
        ys = [r * math.sin(a) for r, a in zip(ranges, angles)]
        
        # Create polygon from all points (already filtered)
        room_points = list(zip(xs, ys))
        
        # Build polygon
        if len(room_points) < 3:
            # Not enough points for a valid polygon
            return Polygon()
        
        poly = Polygon(room_points)
        
        # Fix invalid polygons if necessary
        if not poly.is_valid:
            poly = poly.buffer(0)
        
        return poly

    def boustrophedon_path(self, poly: Polygon, step: float,
                          safety_margin: float = 1.0,
                          corridor_margin: float = 0.5,
                          corner_radius: float = 0.3) -> LineString:
        """
        Generates a smart boustrophedon path that aligns with walls and enters
        narrow corridors.

        Args:
            poly (Polygon): Room polygon.
            step (float): Step between parallel lines of the path.
            safety_margin (float): Safe distance from walls in wide zones (for turns).
            corridor_margin (float): Distance from walls for path generation (allows entering narrow places).
            corner_radius (float): Radius for smoothing corners.

        Returns:
            LineString: Final path for the drone.
        """
        if poly.is_empty:
            return LineString()

        # 1. Automatically determine the best angle based on the longest wall
        angle = self._find_best_path_angle(poly)

        # 2. Create two safety polygons:
        coverage_poly = poly.buffer(-corridor_margin)
        if coverage_poly.is_empty:
            self.logger.warning(f"Room is too narrow even for corridor_margin={corridor_margin}m")
            return LineString()

        primary_safe_poly = poly.buffer(-safety_margin)

        # 3. Rotate polygons to work in aligned coordinate system
        rotated_coverage = rotate(coverage_poly, -angle, origin='centroid', use_radians=False)
        # Rotate primary safety polygon for checking connections
        rotated_primary = rotate(primary_safe_poly, -angle, origin='centroid', use_radians=False)

        minx, miny, maxx, maxy = rotated_coverage.bounds
        if maxy <= miny:
            return LineString()

        # 4. Generate Y-coordinates for path lines (with clipping to bounds)
        y_coords = [miny]
        current_y = miny + step
        while current_y < maxy:
            y_coords.append(current_y)
            current_y += step
        y_coords.append(maxy)
        if len(y_coords) >= 2 and (y_coords[-1] - y_coords[-2]) < 0.5:
            y_coords.pop(-2)  # Remove the second-to-last line if it's too close to the last one

        # 5. Build the path
        path_points = []
        flip = False
        prev_end_point = None

        for y in y_coords:
            line = LineString([(minx - 1, y), (maxx + 1, y)])
            intersection = rotated_coverage.intersection(line)

            if not intersection.is_empty:
                coords = []
                if isinstance(intersection, LineString):
                    coords = list(intersection.coords)
                elif hasattr(intersection, 'geoms'):
                    segments = [g for g in intersection.geoms if isinstance(g, LineString)]
                    if not segments:
                        continue
                    segments.sort(key=lambda s: s.bounds[0], reverse=flip)
                    for seg in segments:
                        coords.extend(list(seg.coords))

                if flip and coords:
                    coords.reverse()

                if coords:
                    start_point = coords[0]
                    if prev_end_point:
                        direct_line = LineString([prev_end_point, start_point])

                        # 6. SMART CONNECTION LOGIC
                        # If direct connection is safe (inside wide polygon), use it
                        if not rotated_primary.is_empty and rotated_primary.contains(direct_line):
                            path_points.append(start_point)
                        else:
                            # Otherwise, we enter/exit a narrow corridor.
                            # Build a safe turn, oriented by corridor geometry.
                            corner_points = self._create_safe_corner(
                                prev_end_point, start_point, rotated_coverage, corner_radius
                            )
                            path_points.extend(corner_points)

                    # Add points of the current line
                    if not path_points:
                        path_points.extend(coords)
                    else:
                        path_points.extend(coords[1:])

                    prev_end_point = coords[-1]

                flip = not flip

        if len(path_points) > 1:
            path = LineString(path_points)
            # 7. Return the path in the original coordinate system
            return rotate(path, angle, origin=coverage_poly.centroid, use_radians=False)

        return LineString()
    
    def _find_best_path_angle(self, poly: Polygon) -> float:
        """
        Analyzes the polygon and finds the angle of its longest dimension using
        the minimum rotated rectangle. This is more robust than finding the
        longest single segment.

        Args:
            poly (Polygon): Room polygon.

        Returns:
            float: Angle in degrees for the optimal boustrophedon path.
        """
        if poly.is_empty or not hasattr(poly, 'exterior') or len(poly.exterior.coords) < 4:
            return 0.0

        # Get the minimum rotated rectangle that encloses the polygon
        mrr = poly.minimum_rotated_rectangle
        
        x, y = mrr.exterior.coords.xy
        coords = list(zip(x, y))

        # Calculate the squared lengths of the two perpendicular sides
        edge_1_len_sq = (coords[1][0] - coords[0][0])**2 + (coords[1][1] - coords[0][1])**2
        edge_2_len_sq = (coords[2][0] - coords[1][0])**2 + (coords[2][1] - coords[1][1])**2

        # Determine which edge is longer and find its angle
        if edge_1_len_sq > edge_2_len_sq:
            p1 = coords[0]
            p2 = coords[1]
        else:
            p1 = coords[1]
            p2 = coords[2]
            
        # Compute the angle of the longest side
        angle_rad = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
        return math.degrees(angle_rad)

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

    def get_room_data(self, 
        distance_from_wall: float = 1,
        b_step: float = 0.8
        ) -> tuple[list[float], list[float], list[Gap], Polygon, LineString]:
        """Process the current scan and produce room geometry, path.

        Изменено: вызывает filtrate_find_gaps (manhattan-подход) и затем filtrate_gaps
        для отсева candidate gaps, которые не имеют стен около обоих концов.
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
            return ranges, angles, gaps, room_polygon, path

        # shift scan
        ranges, angles = self.get_shifted_to_min_data(ranges=ranges, angles=angles)

        # detect gaps (manhattan style via our filtrate_find_gaps)
        # note: we map original start_thresh param to gap_diff implicitly
        filtered_ranges, filtered_angles, gaps = self.filtrate_find_gaps(
            ranges, angles,
            start_thresh=0.8,    # used as gap_diff in Manhattan detector
            min_gap_width=0.3,
            max_gap_width=2.65
        )

        # post-filter gaps: требуют наличия точек около обоих концов (радиус 0.1m)
        kept_gaps = self.filtrate_gaps(filtered_ranges, filtered_angles, gaps)

        # Build polygon from filtered ranges/angles (gap regions are already removed from filtered_ranges)
        room_polygon = self.create_room_polygon(filtered_ranges, filtered_angles)
        self.room_polygon = room_polygon

        # build path
        path = self.boustrophedon_path(
            room_polygon, b_step,
            safety_margin=distance_from_wall,
            corridor_margin=distance_from_wall * 0.65,
            corner_radius=0.3
        )

        # update visualizer (pass the kept gaps)
        if self.visualizer:
            self.visualizer.update_lidar(filtered_ranges, filtered_angles, kept_gaps, room_polygon, path)

        # Return the shifted raw ranges/angles, the kept_gaps, and geometry
        return ranges, angles, kept_gaps, room_polygon, path
    

    def get_view_gap(self, drone_yaw_enu: float, view_deg_enu: float, fov_deg: int = 90) -> Optional[Gap]:
        """
        Scans in a limited "Field of Interest" around a specific global angle
        and returns the most prominent gap found. The drone's current yaw must be provided.

        Args:
            drone_yaw_enu (float): The current absolute yaw of the drone in ENU degrees.
            view_deg_enu (float): The absolute ENU angle (in degrees) to look at.
            fov_deg (int): The total field of view in degrees to scan (e.g., 90 means +/- 45°).

        Returns:
            Optional[Gap]: The widest Gap object found in the FoV, or None if no gap is found.
        """
        self.logger.info(f"Performing a focused scan at {view_deg_enu:.1f}° ENU with a {fov_deg}° FoV.")
        
        full_ranges = self.get_ranges()
        full_angles_rad = self.get_angles()
        
        view_ranges = []
        view_angles = []

        half_fov = fov_deg / 2.0
        for r, angle_rad in zip(full_ranges, full_angles_rad):
            if not math.isfinite(r):
                continue
            
            scan_point_deg_enu = (drone_yaw_enu + math.degrees(angle_rad) + 360) % 360
            
            angle_diff = abs(scan_point_deg_enu - view_deg_enu)
            if angle_diff > 180:
                angle_diff = 360 - angle_diff
            
            if angle_diff <= half_fov:
                view_ranges.append(r)
                view_angles.append(angle_rad)
        
        if len(view_ranges) < 10:
            self.logger.warning("Not enough LiDAR points in the focused view to detect a gap.")
            return None

        filtered_r, filtered_a, candidate_gaps = self.filtrate_find_gaps(
            ranges=view_ranges, angles=view_angles
        )
        final_gaps = self.filtrate_gaps(filtered_r, filtered_a, candidate_gaps)

        if not final_gaps:
            self.logger.warning("No gaps found in the focused view.")
            return None

        best_gap = max(final_gaps, key=lambda g: g.width)
        self.logger.info(f"Focused scan found a gap with width {best_gap.width:.2f}m.")
        
        return best_gap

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

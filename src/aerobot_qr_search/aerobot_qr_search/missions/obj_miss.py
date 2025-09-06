from   enum import Enum
import math
from   typing import override

from   shapely.geometry import LineString, Point

from   aerobot_qr_search.drone import Drone
from   aerobot_qr_search.missions.missions import Mission
from   aerobot_qr_search.global_local import GlobalLocal


class States(Enum):
    TAKEOFF = 'takeoff'
    SCAN = 'scan'
    SEARCH = 'search'


class ObjMiss(Mission):
    FLIGHT_HEIGHT = 2

    def __init__(self, drone: Drone):
        super().__init__(name="ObjMiss Mission :3", drone=drone)
        self.state = None

        self.scan_position = None
        self.scan_yaw = None

        self.room_path = None


    @override
    def on_mission_start(self):
        self.logger.warning('ObjMiss started!')
        self.drone.safe_speed = True
        self.drone.camera_down.enhance_search = True

        self.state = States.TAKEOFF
        self.drone.height = self.FLIGHT_HEIGHT

    @override
    def on_mission_end(self):
        pass

    @override
    def on_setpoint_callback(self):
        self.drone.update_navigation()

        match self.state:
            case States.TAKEOFF:
                self._process_takeoff()
            case States.SCAN:
                self._process_scan()
            case States.SEARCH:
                self._process_search()

    def _process_takeoff(self):
        self.logger.info(f'Height: {self.drone.info_sens.position.z}/{self.drone.height}')
        if self.drone.at_height and self.drone.stable:
            self.state = States.SCAN

    def _process_scan(self):
        position = self.drone.info_sens.position
        yaw = self.drone.info_sens.get_yaw()

        self.scan_position = position
        self.scan_yaw = yaw

        ranges, angles, gaps, poly, path = self.drone.lidar.get_room_data(distance_from_wall=1)
        self.room_path = self._handle_path(path)

        # self.drone.path = self.room_path
        # self.state = States.SEARCH

    def _process_search(self):
        self.logger.info(str(self.drone.at_end))

    def _handle_path(self, scaned_path: LineString) -> LineString:
        """
        Converts a scanned local path into a usable global path.

        - Transforms path from local to global coordinates.
        - Ensures the path begins at drone’s position or continues from old path.
        - Connects scan path with a small transition path.
        - If path already exists, truncates overlapping sections.

        Args:
            scaned_path (LineString): Path detected in local coordinates.

        Returns:
            LineString: Cleaned, global path for drone navigation.
        """
        global_path = GlobalLocal.path_to_global(
            path=scaned_path, yaw_deg=self.scan_yaw,
            origin_x=self.scan_position.x, origin_y=self.scan_position.y
        )
        if not self.room_path:
            global_path = Utils.define_begin_by_drone(self.drone, global_path)
        else:
            global_path = Utils.define_begin_by_old_path(global_path, self.room_path)

        gpx, gpy = global_path.coords[0][0], global_path.coords[0][1]
        global_path = Utils.combine_paths(
            self.drone.build_path_to_point((gpx, gpy)), global_path
        )
        
        if not self.room_path:
            return global_path
        return global_path
        # return self._truncate_path(global_path)
    

    def _truncate_path(self, path: LineString) -> LineString:
        """
        Removes path segments that lie inside the previously scanned polygon.

        This ensures the drone doesn’t re-traverse already covered areas.
        """
        if not self.prev_poly:
            return path

        res_coords = []
        for coord in path.coords:
            if not self.prev_poly.intersects(Point(coord)):
                res_coords.append(coord)

        return LineString(res_coords)
    

class Utils:
    """
    Utility functions for geometry, path processing, and gap handling.
    """

    @staticmethod
    def combine_paths(path1: LineString, path2: LineString) -> LineString:
        """
        Concatenates two paths into one continuous LineString.

        Args:
            path1 (LineString): First path.
            path2 (LineString): Second path.

        Returns:
            LineString: Combined path.
        """
        if path1.is_empty:
            return path2
        elif path2.is_empty:
            return path1
        p1, p2 = list(path1.coords), list(path2.coords)
        return LineString(p1 + p2)

    @staticmethod
    def define_begin_by_drone(drone: Drone, path: LineString) -> LineString:
        """
        Ensures path starts from the end closest to the drone’s current position.

        Args:
            drone (Drone): Drone object with position sensor.
            path (LineString): Candidate path.

        Returns:
            LineString: Correctly oriented path.
        """
        current_pos = drone.info_sens.position
        start_point = path.coords[0]
        end_point = path.coords[-1]

        # Calculate distances from current position to both ends
        start_dist = math.sqrt(
            (start_point[0] - current_pos.x)**2 +
            (start_point[1] - current_pos.y)**2
        )
        end_dist = math.sqrt(
            (end_point[0] - current_pos.x)**2 +
            (end_point[1] - current_pos.y)**2
        )

        if end_dist < start_dist:
            return path.reverse()
        return path

    @staticmethod
    def define_begin_by_old_path(path: LineString, old_path: LineString) -> LineString:
        """
        Aligns a new path with the direction of a previously scanned path.

        Args:
            path (LineString): New path.
            old_path (LineString): Previous path for continuity.

        Returns:
            LineString: Correctly oriented path.
        """
        if path.is_empty or len(path.coords) < 2:
            return path
    
        start_point = path.coords[0]
        end_point = path.coords[-1]
        prev_end = old_path.coords[-1]

        start_to_prev = math.sqrt(
            (start_point[0] - prev_end[0])**2 +
            (start_point[1] - prev_end[1])**2
        )
        end_to_prev = math.sqrt(
            (end_point[0] - prev_end[0])**2 +
            (end_point[1] - prev_end[1])**2
        )

        if end_to_prev < start_to_prev:
            return path.reverse()
        return path

    @staticmethod
    def dist(p1: tuple, p2: tuple) -> float:
        """Computes Euclidean distance between two points."""
        dx = p1[0] - p2[0]
        dy = p1[1] - p2[1]
        return math.hypot(dx, dy)

    @staticmethod
    def find_nearest_gap(gaps: list, pos: tuple) -> tuple:
        """
        Finds the gap closest to a given position.

        Args:
            gaps (list[Gap]): Known gaps.
            pos (tuple): (x, y) position.

        Returns:
            tuple: (nearest_gap, distance). If no gaps, (None, inf).
        """
        if not gaps:
            return None, float('inf')
        min_d = float('inf')
        nearest = None
        for g in gaps:
            gx, gy = g.center
            d = Utils.dist((gx, gy), pos)
            if d < min_d:
                min_d = d
                nearest = g
        return nearest, min_d

    @staticmethod
    def extend_point(origin: tuple, target: tuple, extend_distance: float) -> tuple:
        """
        Extends a point along the vector (origin→target) by given distance.

        Args:
            origin (tuple): Starting point.
            target (tuple): Direction point.
            extend_distance (float): Extra distance.

        Returns:
            tuple: New extended point.
        """
        vx = target[0] - origin[0]
        vy = target[1] - origin[1]
        vlen = math.hypot(vx, vy)
        if vlen == 0:
            return origin
        factor = 1.0 + (extend_distance / vlen)
        return (origin[0] + vx * factor, origin[1] + vy * factor)

    @staticmethod
    def point_in_triangle(pt: tuple, a: tuple, b: tuple, c: tuple) -> bool:
        """
        Checks if a point lies inside a triangle (ABC).

        Args:
            pt (tuple): Test point.
            a, b, c (tuple): Triangle vertices.

        Returns:
            bool: True if inside, False otherwise.
        """
        def sign(p, q, r):
            return (p[0] - r[0]) * (q[1] - r[1]) - (q[0] - r[0]) * (p[1] - r[1])
        d1 = sign(pt, a, b)
        d2 = sign(pt, b, c)
        d3 = sign(pt, c, a)
        has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
        has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
        return not (has_neg and has_pos)

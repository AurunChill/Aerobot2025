from   enum import Enum
import math
from   time import time, sleep

from   shapely.geometry import LineString, Polygon, Point
from   shapely.affinity import translate, rotate
from   shapely.ops import unary_union

from   aerobot_qr_search.drone import Drone
from   aerobot_qr_search.missions.missions import Mission
from   aerobot_qr_search.pathfinder import SafePolygonPlanner
from   aerobot_qr_search.global_local import GlobalLocal
from   aerobot_qr_search.mavros_lidar import Gap


class States(Enum):
    TAKEOFF = 'takeoff'
    SCAN = 'scan'
    RESCAN = 'rescan'
    SEARCH = 'search'
    GAP_MOVE = 'gap_move'
    GAP_SCAN = 'gap_scan' 
    GAP_THROUGH = 'gap_through'

class QrMiss(Mission):
    FLIGHT_HEIGHT = 2

    SCAN_DISTANCE_FROM_WALL = 1
    SCAN_STEP = 0.8

    GAP_INTERSECT_RADIUS = 1.75
    GAP_APPROACH_DIST = 2
    
    DELAY_PAUSE = 1

    RESCAN_SPEED = 25
    SEARCH_SPEED = 25
    MOVE_SPEED = 25

    PLANNER_WALL_OFFSET = 2.5

    def __init__(self, drone: Drone):
        super().__init__(name="QrMiss Mission :3", drone=drone)

        # Scan data
        self.scan_position = None
        self.scan_yaw_enu = None

        # Room data
        self.room_path: LineString = None

        # Gaps
        self.room_gaps: list[Gap] = []
        self.last_room_gaps: list[Gap] = []
        self.entry_gap: Gap = None
        self.gap_idx: int = None
        self.cur_gap_safe_points: list[tuple[float, float]] = []
        
        # Poly data
        self.cur_poly: Polygon = None
        self.prev_poly: Polygon = None
        self.combined_poly: Polygon = None

        # QR data
        self.qr_path: list[str] = []
        self.qr_bottom_value = None

        # Timers
        self._state_timer = time()

        self.state = None

    def on_mission_start(self):
        self.logger.info("QrMiss started!")
        self.state = States.TAKEOFF

    def on_mission_end(self):
        self.logger.info('QrMiss ended!')

    def on_setpoint_callback(self):
        match(self.state):
            case States.TAKEOFF:
                self._process_takeoff()
            case States.SCAN:
                self._process_scan()
            case States.RESCAN:
                self._process_rescan()
            case States.SEARCH:
                self._process_search()
            case States.GAP_MOVE:
                self._process_gap_move()
            case States.GAP_SCAN:
                self._process_gap_scan()
            case States.GAP_THROUGH:
                self._process_gap_through()
            case _:
                self.logger.warning(f'Unknown state')

        if time() - self._state_timer > 1.5:
            self.logger.info(f'Current state: {self.state}')
            self._state_timer = time()

    ##############################################################
    ###                 PROCESS FUNCTIONS                      ###
    ##############################################################

    def _process_takeoff(self):
        if self.drone.take_off(height=self.FLIGHT_HEIGHT):
            self.state = States.SCAN

    def _process_scan(self):
        if not self.drone.is_stable():
            return
        
        scan_data = self.drone.lidar.get_room_data(
            distance_from_wall=self.SCAN_DISTANCE_FROM_WALL,
            b_step=self.SCAN_STEP, b_angle=0.0
        )
        ranges, angles, gaps, room_polygon, path = scan_data
        self.drone.visualizer.update_lidar(ranges, angles, gaps, room_polygon, path)

        self.scan_position = self.drone.loc_pos_sensor.get_position()
        self.scan_yaw_enu = self.drone.imu_sensor.get_yaw_ENU()

        self._handle_polygon(scaned_polygon=room_polygon)
        is_new_gaps = self._handle_gaps(scaned_gaps=gaps)
        res_path = self._handle_path(scaned_path=path)

        if self.room_path:
            if not is_new_gaps and res_path.is_empty:
                self.logger.error("No new data found after scan!")
                self._clear_room_data()
        else:
            self.room_path = res_path
            if is_new_gaps and self.qr_bottom_value is not None:
                self._add_gap_path(gap_index=self.gap_idx)
                self.state = States.GAP_MOVE
            elif not is_new_gaps and self.qr_bottom_value is not None:
                gx, gy = self.room_path.coords[-1][0], self.room_path.coords[-1][1]
                self._get_planner_path(goal=(gx, gy))
                self.state = States.RESCAN
            else:
                self.drone.move_along(path=res_path, height=self.FLIGHT_HEIGHT, speed=self.SEARCH_SPEED)
                self.state = States.SEARCH
                sleep(self.DELAY_PAUSE)

    def _process_rescan(self):
        if self.drone.is_at_path_end():
            self.state = States.SCAN
        self.drone.update_navigation()

    def _process_search(self):
        if self.drone.camera_down.last_qr_data:
            qr_value = self.drone.camera_down.last_qr_data[0]
            if qr_value and qr_value != self.qr_bottom_value:
                qr_data = self.drone.camera_down.get_qr_with_offset()
                if self._validate_floor_qr(qr_data):
                    self.qr_bottom_value = qr_value
                    self.qr_path.append(qr_value)
                    self.gap_idx = 0
                    self._add_gap_path(gap_index=self.gap_idx)
                    self.state = States.GAP_MOVE
        elif self.drone.is_at_path_end():
            gx, gy = self.room_path.coords[-1][0], self.room_path.coords[-1][1]
            self._get_planner_path(goal=(gx, gy))
            self.state = States.SCAN
        
        self.drone.update_navigation()

    def _process_gap_move(self):
        if hasattr(self.drone, 'target_yaw') and self.drone.target_yaw is not None:
            current_yaw = self.drone.imu_sensor.get_yaw_ENU()
            self.logger.warning(f"Rotating: current={current_yaw:.1f}°, target={self.drone.target_yaw:.1f}°")
        
        self.drone.update_navigation()

        if self.drone.is_at_path_end() and self.drone.rotated:
            self.logger.info(f"Arrived at gap #{self.gap_idx}. Starting QR scan.")
            self.state = States.GAP_SCAN 
            self._state_timer = time()

    def _process_gap_scan(self):
        # Дрон должен просто висеть на месте и не двигаться
        self.drone.velocity_sp.hover()

        qr_data_at_gap = self._find_gap_qr()

        if qr_data_at_gap is None:
            return

        if qr_data_at_gap == self.qr_bottom_value:
            self.logger.warning(f"Correct QR found for gap #{self.gap_idx}: '{qr_data_at_gap}'")
            target_point = self.cur_gap_safe_points[1] # Точка за проемом
            target_path = self.drone.build_path_to_point(position=target_point)
            self.drone.move_along(path=target_path, height=self.FLIGHT_HEIGHT, speed=self.MOVE_SPEED)
            self.state = States.GAP_THROUGH
        else:
            self.logger.warning(f"Incorrect QR at gap #{self.gap_idx}: found '{qr_data_at_gap}', expected '{self.qr_bottom_value}'. Moving on.")
            self._move_to_next_gap()

    def _process_gap_through(self):
        self.drone.update_navigation()
        if self.drone.is_at_path_end():
            if self.gap_idx is not None and self.gap_idx < len(self.room_gaps):
                self.entry_gap = self.room_gaps[self.gap_idx]
            self.drone.stop_movement()
            self.last_room_gaps = self.room_gaps
            self._clear_room_data()
            self.state = States.SCAN

    ##############################################################
    ###                  HELPER FUNCTIONS                      ###
    ##############################################################

    def _handle_polygon(self, scaned_polygon: Polygon):
        global_polygon = rotate(scaned_polygon, self.scan_yaw_enu, origin=(0, 0), use_radians=False)
        global_polygon = translate(global_polygon, xoff=self.scan_position.x, yoff=self.scan_position.y)
        
        if self.cur_poly:
            self.prev_poly, self.cur_poly = self.cur_poly, global_polygon
        
        if self.combined_poly is None:
            self.combined_poly = global_polygon
        else:
            self.combined_poly = unary_union([self.combined_poly, global_polygon])

    def _handle_gaps(self, scaned_gaps: list[Gap]) -> bool:
        gaps = []
        for gap in scaned_gaps:
            global_x1, global_y1 = GlobalLocal.local_to_global_at_position(
                gap.x1, gap.y1, self.scan_position.x, self.scan_position.y, self.scan_yaw_enu
            )
            global_x2, global_y2 = GlobalLocal.local_to_global_at_position(
                gap.x2, gap.y2, self.scan_position.x, self.scan_position.y, self.scan_yaw_enu
            )
            gaps.append(Gap(
                x1=global_x1, y1=global_y1,
                x2=global_x2, y2=global_y2,
                start_idx=gap.start_idx, end_idx=gap.end_idx
            ))

        new_gaps_found = False
        for gap in gaps:
            if self._is_new_gap(gap):
                self.logger.info(f"New gap detected: {str(gap)}")
                self.room_gaps.append(gap)
                new_gaps_found = True
        return new_gaps_found
        
    def _is_new_gap(self, gap: Gap) -> bool:
        if self.entry_gap and gap.in_range(other=self.entry_gap, radius=self.GAP_INTERSECT_RADIUS):
            self.logger.debug(f"Ignoring newly scanned gap as it matches the entry gap.")
            return False

        for existing_gap in self.room_gaps:
            if gap.in_range(other=existing_gap, radius=self.GAP_INTERSECT_RADIUS):
                return False
                
        return True
    
    def _handle_path(self, scaned_path: LineString) -> LineString:
        global_path = GlobalLocal().linestring_to_global(
            line=scaned_path, yaw_enu_deg=self.scan_yaw_enu,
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
        return self._truncate_path(global_path)
        
    def _truncate_path(self, path: LineString) -> LineString:
        if not self.prev_poly:
            return path
        
        res_coords = []
        for coord in path.coords:
            if not self.prev_poly.intersects(Point(coord)):
                res_coords.append(coord)

        return LineString(res_coords)
    
    def _clear_room_data(self):
        self.room_path: LineString = None
        self.room_gaps: list[Gap] = []
        self.last_room_gaps: list[Gap] = []
        self.gap_idx = 0
        self.cur_poly: Polygon = None
        self.prev_poly: Polygon = None
        self.combined_poly: Polygon = None
        self.room_gaps: list[Gap] = []
        self.cur_gap_safe_points: list[tuple[float, float]] = []
        self.qr_bottom_value = None

    def _validate_floor_qr(self, qr_data: tuple[str, tuple[float, float]]) -> bool:
        qr_value, local_offset = qr_data

        if not local_offset:
            return True

        pos = self.drone.loc_pos_sensor.get_position()
        yaw = self.drone.imu_sensor.get_yaw_ENU()

        qr_off_x, qr_off_y = local_offset
        qr_global_x, qr_global_y = GlobalLocal.local_to_global_offset(
            local_forward=qr_off_x,
            local_right=qr_off_y,
            yaw_enu_deg=yaw
        )
        qr_global_x += pos.x
        qr_global_y += pos.y

        if not self.room_gaps:
            self.logger.warning("No known gaps -> accepting QR as in-room")
            return True

        qr_dist = math.hypot(qr_global_x - pos.x, qr_global_y - pos.y)
        nearest_gap, min_gap_dist = Utils.find_nearest_gap(self.room_gaps, (pos.x, pos.y))

        if nearest_gap is None:
            self.logger.warning("No nearest gap found -> accepting QR as in-room")
            return True

        if qr_dist < min_gap_dist:
            self.logger.warning(f"QR {qr_value} accepted - closer than gap (QR dist: {qr_dist:.2f}, gap dist: {min_gap_dist:.2f})"),
            return True

        v1 = (nearest_gap.x1, nearest_gap.y1)
        v2 = (nearest_gap.x2, nearest_gap.y2)
        origin = (pos.x, pos.y)

        v1_len = Utils.dist(origin, v1)
        v2_len = Utils.dist(origin, v2)

        if v1_len > 0 and v2_len > 0:
            extend_distance = 10.0
            p1 = Utils.extend_point(origin, v1, extend_distance)
            p2 = Utils.extend_point(origin, v2, extend_distance)

            inside = Utils.point_in_triangle((qr_global_x, qr_global_y), origin, p1, p2)
            if inside:
                self.logger.warning(f"QR {qr_value} is behind gap (inside detection triangle)")
                return False

        self.logger.warning(f"QR {qr_value} accepted - in room")
        return True

    def _find_gap_qr(self) -> str:
        cv_image = self.drone.camera.get_cv_image()
        if cv_image is None:
            return None
        qr_data, _ = self.drone.camera.detect_qr(cv_image)
        if not qr_data or qr_data == '':
            return None
        return qr_data

    def _move_to_next_gap(self):
        self.gap_idx += 1
        if self.gap_idx >= len(self.room_gaps):
            self.logger.error("No more gaps to check. Rescanning.")
            self.state = States.RESCAN
        else:
            self._add_gap_path(gap_index=self.gap_idx)
            self.state = States.GAP_MOVE
        
    def _get_planner_path(self, goal: tuple[float, float]) -> LineString:
        planner = SafePolygonPlanner(
            room_polygon=self.combined_poly,
            default_margin=self.PLANNER_WALL_OFFSET
        )
        cur_position = self.drone.loc_pos_sensor.get_position()

        res_path = planner.find_path(
            start=(cur_position.x, cur_position.y),
            goal=goal
        )

        if self.drone.visualizer:
            self.drone.visualizer.add_path(path=list(res_path.coords))

        return res_path

    def _add_gap_path(self, gap_index: int):
        gap = self.room_gaps[gap_index]
        self.logger.info(f"Approaching gap {gap_index}: center ({gap.center[0]:.2f}, {gap.center[1]:.2f})")

        gap_center_path = self._get_planner_path((gap.center[0], gap.center[1]))
        point1, point2 = gap.find_approach_points(self.GAP_APPROACH_DIST)

        approach_p, farther_p = self._choose_approach_points(
            point1, point2, gap_center_path=gap_center_path
        )
        turn_relative_enu_angle = self._get_gap_turn_angle(approach_p, farther_p)
        self.cur_gap_safe_points = [approach_p, farther_p]
        
        safe_path = self._get_planner_path(approach_p)
        
        # Send path to visualizer
        if self.drone.visualizer and safe_path:
            self.drone.visualizer.add_path(
                list(safe_path.coords),
                title=f"Path to gap {gap_index}",
                color='red'
            )
    
        self.drone.move_along(path=safe_path, height=self.FLIGHT_HEIGHT, speed=self.MOVE_SPEED)
        self.drone.rotate_to(degree=turn_relative_enu_angle, system='enu')
        self.logger.warning(f"Gap {gap_index}: Flying to ({approach_p[0]:.2f}, {approach_p[1]:.2f})")
        
    def _choose_approach_points(
            self, point1: tuple, point2: tuple, 
            gap_center_path: LineString
        ) -> tuple[tuple[float, float], tuple[float, float]]:
        dist_point = gap_center_path.coords[-2]
        dx, dy = dist_point[0], dist_point[1]
        dist1 = math.sqrt((point1[0] - dx)**2 + (point1[1] - dy)**2)
        dist2 = math.sqrt((point2[0] - dx)**2 + (point2[1] - dy)**2)

        if dist1 <= dist2:
            return point1, point2
        else:
            return point2, point1

    def _get_gap_turn_angle(
            self, target_point: tuple[float, float], farther_point: tuple[float, float]
        ) -> float: 
        doorway_angle = math.atan2(
            farther_point[1] - target_point[1],
            farther_point[0] - target_point[0]
        )
        doorway_angle_deg = (math.degrees(doorway_angle) + 360) % 360
        
        drone_angle_deg = self.drone.imu_sensor.get_yaw_ENU()
        relative_angle = doorway_angle_deg - drone_angle_deg

        if relative_angle > 180:
            relative_angle -= 360
        elif relative_angle < -180:
            relative_angle += 360
            
        self.logger.info(f"Calculated rotation: from {drone_angle_deg:.1f}° to {doorway_angle_deg:.1f}°. Relative turn: {relative_angle:.1f}°")
        
        return relative_angle


class Utils:
    @staticmethod
    def combine_paths(path1: LineString, path2: LineString) -> LineString:
        if path1.is_empty:
            return path2
        elif path2.is_empty:
            return path1
        p1, p2 = list(path1.coords), list(path2.coords)
        return LineString(p1 + p2)

    @staticmethod
    def define_begin_by_drone(drone: Drone, path: LineString) -> LineString:
        current_pos = drone.loc_pos_sensor.get_position()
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
            return LineString(list(path.coords)[::-1]) 
        return path

    @staticmethod
    def define_begin_by_old_path(path: LineString, old_path: LineString) -> LineString:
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
        dx = p1[0] - p2[0]
        dy = p1[1] - p2[1]
        return math.hypot(dx, dy)

    @staticmethod
    def find_nearest_gap(gaps: list, pos: tuple) -> tuple:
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
        vx = target[0] - origin[0]
        vy = target[1] - origin[1]
        vlen = math.hypot(vx, vy)
        if vlen == 0:
            return origin
        factor = 1.0 + (extend_distance / vlen)
        return (origin[0] + vx * factor, origin[1] + vy * factor)

    @staticmethod
    def point_in_triangle(pt: tuple, a: tuple, b: tuple, c: tuple) -> bool:
        def sign(p, q, r):
            return (p[0] - r[0]) * (q[1] - r[1]) - (q[0] - r[0]) * (p[1] - r[1])
        d1 = sign(pt, a, b)
        d2 = sign(pt, b, c)
        d3 = sign(pt, c, a)
        has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
        has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
        return not (has_neg and has_pos)
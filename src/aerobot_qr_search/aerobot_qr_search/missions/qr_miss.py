from   enum import Enum
import math
from   time import time

from   shapely.geometry import LineString, Polygon, Point
from   shapely.affinity import translate, rotate
from   shapely.ops import unary_union

from   aerobot_qr_search.drone import Drone
from   aerobot_qr_search.missions.missions import Mission
from   aerobot_qr_search.pathfinder import SafePolygonPlanner
from   aerobot_qr_search.global_local import GlobalLocal
from   aerobot_qr_search.mavros_lidar import Gap


class States(Enum):
    """Mission states for the QR search mission."""

    TAKEOFF = 'takeoff'
    SCAN = 'scan'
    RESCAN = 'rescan'
    SEARCH = 'search'
    GAP_MOVE = 'gap_move'
    GAP_SCAN = 'gap_scan'
    GAP_THROUGH_CENTER = 'gap_through_center'
    GAP_THROUGH_BEHIND = 'gap_through_behind'
    FIND_LAND = 'find_land'
    ALIGN_TO_LAND = 'align_land'
    LANDING = 'landing'


class QrMiss(Mission):
    """Mission for exploring environments and locating QR codes."""

    FLIGHT_HEIGHT = 2

    SCAN_DISTANCE_FROM_WALL = 1.1
    SCAN_STEP = 0.75

    GAP_INTERSECT_RADIUS = 1.75
    GAP_APPROACH_DIST = 2

    PLANNER_WALL_OFFSET = 2.5

    CAMERA_QR_FRAME_WIDTH_FILTER = 0.066

    def __init__(self, drone: Drone):
        """Initialize the Qr mission with a given drone instance."""
        super().__init__(name="QrMiss Mission :3", drone=drone)

        # Scan data
        self.scan_position = None
        self.scan_yaw = None

        # Room data
        self.room_path: LineString = None

        # Gaps
        self.room_gaps: list[Gap] = []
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
        self.qr_rejected: list[str] = []
        self.landing_qr_found = False

        # Landing
        self.landing_check_interval = 0.3
        self.last_landing_check = 0
        self.last_qr_position = None
        self.qr_lost_time = None

        # Timers
        self._state_timer = time()
        self.mission_start_time = None
        self.mission_completed = False

        self.state = None

    def on_mission_start(self):
        """Handle mission startup procedures.

        - Configure cameras for QR detection.
        - Record mission start time.
        - Transition to takeoff state.
        """
        self.logger.info("QrMiss started!")
        self.mission_start_time = time()

        self.drone.safe_speed = True
        self.drone.height = self.FLIGHT_HEIGHT
        self.drone.camera.enhance_search = True
        self.drone.camera.multidetect = True
        self.drone.camera_down.enhance_search = True
        self.drone.camera_down.multidetect = True

        self.state = States.TAKEOFF

    def on_mission_end(self):
        """Handle mission completion cleanup."""
        self.mission_completed = True
        self.logger.info('QrMiss ended!')

    def on_setpoint_callback(self):
        """Main loop callback executed periodically to process mission states.

        - Dispatches handling to the current mission state.
        - Logs state changes periodically.
        """
        if self.mission_completed:
            return
        
        self.drone.update_navigation()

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
            case States.GAP_THROUGH_CENTER:
                self._process_gap_through_center()
            case States.GAP_THROUGH_BEHIND:
                self._process_gap_through_behind()
            case States.FIND_LAND:
                self._process_find_land()
            case States.ALIGN_TO_LAND:
                self._process_align_to_land()
            case States.LANDING:
                self._process_landing()
            case _:
                self.logger.warning(f'Unknown state')

        if time() - self._state_timer > 1.5:
            self.logger.info(f'Current state: {self.state}')
            self._state_timer = time()

    ##############################################################
    ###                 PROCESS FUNCTIONS                      ###
    ##############################################################

    def _process_takeoff(self):
        """Execute takeoff and transition to scanning once successful."""
        if self.drone.at_height and self.drone.stable: self.state = States.SCAN

    def _process_scan(self):
        """Perform room scanning, detect polygons, paths, and gaps.

        - Run initial scan or rescan depending on mission state.
        - Handle new paths, gaps, and QR detection.
        - Transition into searching or gap movement.
        """
        if not self.drone.stable: return

        self.scan_position = self.drone.info_sens.position
        self.scan_yaw = self.drone.info_sens.get_yaw()

        scan_data = self._define_short()
        ranges, angles, gaps, room_polygon, path = scan_data

        if self.drone.visualizer:
            self.drone.visualizer.update_lidar(ranges, angles, gaps, room_polygon, path)

        self._handle_polygon(scaned_polygon=room_polygon)
        is_new_gaps = self._handle_gaps(scaned_gaps=gaps)
        res_path = self._handle_path(scaned_path=path)

        # Case 1: This is the very first scan in a new room (room_path does not exist yet)
        if self.room_path is None:
            if res_path.is_empty:
                self.logger.error("Initial scan failed to produce a path. Retrying scan.")
                self._clear_room_data()
                return

            self.room_path = res_path
            self.logger.info("First scan complete. Starting initial search path.")
            self.drone.path = res_path
            self.state = States.SEARCH
            return

        # Case 2: This is a re-scan (room_path already exists)
        if self.room_path:
            # Priority 1: A floor QR is found AND new gaps are detected -> Go to gap
            if self.qr_bottom_value is not None and is_new_gaps:
                self.logger.info("New gaps found during rescan. Moving to the next gap.")
                # The gap_idx should be pointing to the new gap
                unchecked_gaps = [(i, gap) for i, gap in enumerate(self.room_gaps) if not gap.checked]
                if unchecked_gaps:
                    unchecked_gaps.sort(key=lambda x: x[1].dist_to_drone)
                    self.gap_idx = unchecked_gaps[0][0]
                    self.logger.info(f"New gaps found during rescan. Moving to nearest unchecked gap #{self.gap_idx}.")
                    self._add_gap_path(gap_index=self.gap_idx)
                    self.state = States.GAP_MOVE
                    return

            # Priority 2: A floor QR is found, but NO new gaps AND NO new path -> Dead end
            if self.qr_bottom_value is not None and not is_new_gaps and res_path.is_empty:
                self.logger.error("Rescan yielded no new info in a room with a QR code. Resetting room.")
                self._clear_room_data() # Full reset
                self.state = States.SCAN # Start over in the same room
                return

            # All other cases: Continue searching along any new path found.
            if not res_path.is_empty:
                self.logger.info("Rescan provided a new path segment. Continuing search.")
                self.room_path = Utils.combine_paths(self.room_path, res_path)
                self.drone.path = res_path
                self.state = States.SEARCH
            else:
                self.logger.info("No new path and no QR code found. Retrying scan.")
                self._clear_room_data()
                self.state = States.SCAN

    def _process_rescan(self):
        """Perform re-scan when at the end of the path."""
        if self.drone.at_end:
            self.state = States.SCAN

    def _process_search(self):
        """Follow the current path, scanning for floor QR codes.

        - Detect and validate new QR codes.
        - Add paths to gaps when QR codes are found.
        - Restart scanning if no more path remains.
        """
        if self.drone.camera_down.last_qr_data:
            qr_value = self.drone.camera_down.last_qr_data[0]
            if qr_value and qr_value != self.qr_bottom_value:
                qr_data = self.drone.camera_down.get_qr_with_offset()
                if qr_data is None:
                    return
                if self._validate_floor_qr(qr_data):
                    self.qr_bottom_value = qr_value
                    self.qr_path.append(qr_value)

                    position = self.drone.info_sens.position

                    for gap in self.room_gaps:
                        gx, gy = gap.center
                        gap.dist_to_drone = math.hypot(gx - position.x, gy - position.y)

                    self.room_gaps.sort(key=lambda g: (g.checked, g.dist_to_drone))

                    self.gap_idx = None
                    for idx, g in enumerate(self.room_gaps):
                        if not g.checked:
                            self.gap_idx = idx
                            break
                    if self.gap_idx is None:
                        self.gap_idx = 0

                    self._add_gap_path(gap_index=self.gap_idx)
                    self.state = States.GAP_MOVE
        elif self.drone.at_end:
            self.state = States.SCAN


    def _process_gap_move(self):
        """Navigate towards the current gap for further scanning.

        - Rotate to align with target yaw if required.
        - Transition to gap scanning when gap is reached.
        """
        if self.drone.target_yaw is not None:
            current_yaw = self.drone.info_sens.get_yaw()
            current_yaw = (current_yaw + 180) % 360 - 180

        if self.drone.at_end and self.drone.rotated:
            self.logger.info(f"Arrived at gap #{self.gap_idx}. Starting QR scan.")
            self.state = States.GAP_SCAN
            self._state_timer = time()

    def _process_gap_scan(self):
        """Scan at the current gap for QR codes.

        - If the expected QR is found, plan a reactive path through the gap.
        - If an unexpected QR is found, skip the gap and move to the next one.
        """
        qr_data_at_gap = self._find_gap_qr()

        if qr_data_at_gap is None:
            return
        
        gap = self.room_gaps[self.gap_idx]
        if qr_data_at_gap == self.qr_bottom_value:
            self.logger.warning(f"Correct QR found for gap #{self.gap_idx}. Engaging reactive flight mode.")
            gap.checked = True
            position = self.drone.info_sens.position

            _, _, gaps, _, _ = self.drone.lidar.get_room_data()
            for g in gaps:
                gg = GlobalLocal.gap_to_global(g, position.x, position.y, self.drone.info_sens.get_yaw())
                if gg.in_range(other=gap, radius=0.5):
                    gap = gg
                    self.logger.info(f"Gap #{self.gap_idx} updated from {self.room_gaps[self.gap_idx].center} to {gap.center}")
                    break
            self.drone.path = Point(gap.center[0], gap.center[1])

            self.state = States.GAP_THROUGH_CENTER
        else:
            gap.checked = True
            self.logger.warning(f"Incorrect QR at gap #{self.gap_idx}: found '{qr_data_at_gap}', expected '{self.qr_bottom_value}'. Moving on.")
            self._move_to_next_gap()
    
    def _process_gap_through_center(self):
        """Navigate through a detected gap using reactive control."""
        if self.drone.at_end:
            gap = self.room_gaps[self.gap_idx]
            point1, point2 = gap.find_approach_points(self.GAP_APPROACH_DIST)
            _, farther_p = self._choose_approach_points(point1, point2)
            self.drone.path = Point(farther_p[0], farther_p[1])
            self.state = States.GAP_THROUGH_BEHIND

    def _process_gap_through_behind(self):
        """Handle navigation through a detected gap.

        - Confirm successful traversal.
        - Store entry gap information.
        - Decide whether to continue exploring or start landing search,
          depending on the number of collected QR codes.
        """
        if self.drone.at_end:
            self.logger.info("Successfully passed behind the gap using reactive control.")
            if self.gap_idx is not None and self.gap_idx < len(self.room_gaps):
                self.entry_gap = self.room_gaps[self.gap_idx]

            if self.drone.visualizer:
                self.drone.visualizer.clear_paths()

            if len(self.qr_path) >= 5:
                self.logger.info(f"Collected {len(self.qr_path)} QR codes: {self.qr_path}. Starting landing search.")
                self.state = States.FIND_LAND
            else:
                self.logger.info(f"Collected {len(self.qr_path)} QR codes: {self.qr_path}. Need more codes, continuing exploration.")
                self._clear_room_data()
                self.state = States.SCAN

    def _process_find_land(self):
        """Search for landing QR codes.

        - Perform scanning for new areas when the path ends.
        - Handle transitions into a landing area search path.
        - Update navigation and manage fallback if no landing QR is found.
        """
        self._check_landing_qr()

        if self.drone.at_end and not self.landing_qr_found:
            self.logger.info("Landing QR not found. Scanning for new areas.")

            if not self.drone.stable: return

            self.scan_position = self.drone.info_sens.position
            self.scan_yaw = self.drone.info_sens.get_yaw()

            try:
                scan_data = self._define_short()
                ranges, angles, gaps, room_polygon, path = scan_data
                if self.drone.visualizer:
                    self.drone.visualizer.update_lidar(ranges, angles, gaps, room_polygon, path)

                self._handle_polygon(scaned_polygon=room_polygon)
                res_path = self._handle_path(scaned_path=path)

                if self.room_path is None:
                    if res_path.is_empty:
                        self.logger.warning("No landing area path found. Hovering.")
                        return

                    self.room_path = res_path
                    self.logger.info("Starting landing area search path.")
                    self.drone.path = res_path
                else:
                    if not res_path.is_empty:
                        self.logger.info("Found new landing area. Clearing data and starting fresh search.")
                        self._clear_landing_data()
                        self.room_path = res_path
                        self.drone.path = res_path
                    else:
                        self.logger.info("No new landing areas found. Search complete.")
            except Exception as e:
                self.logger.error(f"Error during landing area scan: {e}")

    def _process_align_to_land(self):
        """Align the drone with the landing QR code.

        - Continuously adjust position and orientation until QR is centered.
        - Attempt recovery if QR is temporarily lost.
        - Transition to landing once alignment is sufficient or recovery fails.
        """
        if self.drone.at_end:
            target_code = "".join(self.qr_path)
            try:
                qr_data = self.drone.camera_down.get_qr_by_data(target_code)

                if qr_data:
                    self.qr_lost_time = None
                    offset = qr_data[2]
                    self.last_qr_position = offset

                    is_centered = self.drone.camera_down.is_qr_centered(
                        target_data=target_code,
                        threshold_percent=10.0 
                    )

                    if is_centered:
                        self.logger.info("Landing QR is perfectly centered. Proceeding to land.")
                        self.drone.height = 0.0
                        self.state = States.LANDING
                        return

                    if abs(offset[0]) > 0.1 or abs(offset[1]) > 0.1:
                        self.logger.info(f"Fine-tuning alignment: offset=({offset[0]:.3f}, {offset[1]:.3f})")
                        self._move_to_qr_center(offset)
                        return

                    self.logger.info("Offset is small enough, proceeding to land")
                    self.drone.height = 0.0
                    self.state = States.LANDING

                else:
                    if self.qr_lost_time is None:
                        self.qr_lost_time = time()
                        self.logger.warning("QR code lost from view, starting recovery")

                    if time() - self.qr_lost_time > 2.0:
                        if self.last_qr_position is not None:
                            self.logger.info(f"Attempting recovery to last QR position: {self.last_qr_position}")
                            recovery_offset = (self.last_qr_position[0] * 0.8, self.last_qr_position[1] * 0.8)
                            self._move_to_qr_center(recovery_offset)
                            self.qr_lost_time = None
                        else:
                            self.logger.warning("No previous QR position saved, proceeding to land")
                            self.drone.height = 0.0
                            self.state = States.LANDING

            except Exception as e:
                self.logger.error(f"Error during alignment check: {e}")
                self.drone.height = 0.0
                self.state = States.LANDING

    def _process_landing(self):
        """Execute the final landing sequence.

        - Log mission completion time.
        - Initiate landing through the drone interface.
        - Mark mission as completed and clear the mission state.
        """
        self.logger.info("Final landing sequence initiated.")

        if self.drone.at_height:
            if self.mission_start_time:
                total_time = time() - self.mission_start_time
                minutes = int(total_time // 60)
                seconds = total_time % 60
                self.logger.info(f"=== MISSION COMPLETED IN {minutes}m {seconds:.1f}s ===")
            else:
                self.logger.info("=== MISSION COMPLETED ===")

            self.drone.land_client.land()
            self.mission_completed = True
            self.state = None

    ##############################################################
    ###                  HELPER FUNCTIONS                      ###
    ##############################################################

    def _handle_polygon(self, scaned_polygon: Polygon):
        """
        Integrates a newly scanned local room polygon into the global map.

        - Rotates and translates the polygon into the global ENU coordinate frame.
        - Updates `cur_poly` (current scan) and `prev_poly` (last scan).
        - Expands `combined_poly` (union of all scanned polygons so far).

        Args:
            scaned_polygon (Polygon): Room outline detected in local coordinates.
        """
        rotation_angle = self.scan_yaw if self.drone.yaw_system.lower() == 'enu' else 90.0 - self.scan_yaw
        
        global_polygon = rotate(scaned_polygon, rotation_angle, origin=(0, 0), use_radians=False)
        global_polygon = translate(global_polygon, xoff=self.scan_position.x, yoff=self.scan_position.y)

        if self.cur_poly:
            self.prev_poly, self.cur_poly = self.cur_poly, global_polygon
        else:
            self.cur_poly = global_polygon

        if self.combined_poly is None:
            self.combined_poly = global_polygon
        else:
            self.combined_poly = unary_union([self.combined_poly, global_polygon])

    def _handle_gaps(self, scaned_gaps: list[Gap]) -> bool:
        """
        Processes newly detected gaps (doorways/passages).

        - Transforms local gaps into global coordinates.
        - Adds only new, non-duplicate gaps to `room_gaps`.
        - Returns whether any new gaps were found.

        Args:
            scaned_gaps (list[Gap]): List of gaps detected in local frame.

        Returns:
            bool: True if new unique gaps were added, False otherwise.
        """
        gaps = []
        position = self.drone.info_sens.position
        for gap in scaned_gaps:
            global_gap = GlobalLocal.gap_to_global(
                gap, self.scan_position.x, self.scan_position.y, self.scan_yaw
            )
            gaps.append(global_gap)

        new_gaps_found = False
        for gap in gaps:
            if self._is_new_gap(gap):
                self.logger.info(f"New gap detected: {str(gap)}")
                self.room_gaps.append(gap)
                new_gaps_found = True
        
        for gap in self.room_gaps:
            gap.dist_to_drone = math.sqrt(
                (gap.center[0] - position.x)**2 + (gap.center[1] - position.y)**2
            )

        self.room_gaps.sort(key=lambda g: (g.checked, g.dist_to_drone))

        return new_gaps_found

    def _is_new_gap(self, gap: Gap) -> bool:
        """
        Checks whether a scanned gap is truly new.

        - Ignores gaps overlapping with entry gap (to avoid redundancy).
        - Compares against already stored `room_gaps` using intersection radius.
        """
        if self.entry_gap and gap.in_range(other=self.entry_gap, radius=self.GAP_INTERSECT_RADIUS):
            self.logger.debug(f"Ignoring newly scanned gap as it matches the entry gap.")
            return False

        for existing_gap in self.room_gaps:
            if gap.in_range(other=existing_gap, radius=self.GAP_INTERSECT_RADIUS):
                return False

        return True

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
        return self._truncate_path(global_path)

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

    def _clear_room_data(self):
        """Resets all stored data related to the current room."""
        self.room_path: LineString = None
        self.room_gaps: list[Gap] = []
        self.gap_idx = None
        self.cur_poly: Polygon = None
        self.prev_poly: Polygon = None
        self.combined_poly: Polygon = None
        self.room_gaps: list[Gap] = []
        self.cur_gap_safe_points: list[tuple[float, float]] = []
        self.qr_bottom_value = None
        self.qr_rejected = []

    def _clear_landing_data(self):
        """Resets data used only for landing."""
        self.room_path: LineString = None
        self.cur_poly: Polygon = None
        self.prev_poly: Polygon = None
        self.combined_poly: Polygon = None
        self.landing_qr_found = False
        self.last_landing_check = 0

    def _validate_floor_qr(self, qr_data: tuple[str, tuple[float, float]]) -> bool:
        """
        Determines if a detected QR code lies inside the current room.

        - Transforms QR local offset into global coordinates.
        - If no gaps are known, assumes QR is inside room.
        - If QR is closer than nearest gap → accept as valid.
        - If QR lies geometrically behind a gap → reject as outside.

        Args:
            qr_data (tuple): (QR string, local offset (x,y)).

        Returns:
            bool: True if QR is valid for this room, False otherwise.
        """
        self.logger.warning(f"validate_floor_qr: qr_data={qr_data}")
        qr_value, local_offset = qr_data

        if qr_value in self.qr_rejected:
            return False

        if not qr_value or local_offset is None:
            self.logger.warning("validate_floor_qr: invalid qr_data")
            return False

        pos = self.drone.info_sens.position
        yaw = self.drone.info_sens.get_yaw()

        self.logger.warning(f"validate_floor_qr: position={pos}, yaw={yaw}")

        qr_off_x, qr_off_y = local_offset
        qr_global_x, qr_global_y = GlobalLocal.to_global_offset(
            local_forward=qr_off_x,
            local_right=qr_off_y,
            yaw_deg=yaw
        )
        qr_global_x += pos.x
        qr_global_y += pos.y

        self.logger.warning(f"validate_floor_qr: qr_global_x={qr_global_x}, qr_global_y={qr_global_y}")

        if not self.room_gaps:
            self.logger.warning("validate_floor_qr: no gaps -> accepting QR as in-room")
            return True

        self.logger.warning(f"validate_floor_qr: room_gaps={self.room_gaps}")

        qr_dist = math.hypot(qr_global_x - pos.x, qr_global_y - pos.y)
        nearest_gap, min_gap_dist = Utils.find_nearest_gap(self.room_gaps, (pos.x, pos.y))

        if nearest_gap is None:
            self.logger.warning("validate_floor_qr: no nearest gap found -> accepting QR as in-room")
            return True

        self.logger.warning(f"validate_floor_qr: nearest_gap={nearest_gap}, min_gap_dist={min_gap_dist}")

        if qr_dist < min_gap_dist:
            self.logger.warning(f"validate_floor_qr: QR {qr_value} accepted - closer than gap (QR dist: {qr_dist:.2f}, gap dist: {min_gap_dist:.2f})"),
            return True

        v1 = (nearest_gap.x1, nearest_gap.y1)
        v2 = (nearest_gap.x2, nearest_gap.y2)
        origin = (pos.x, pos.y)

        self.logger.warning(f"validate_floor_qr: v1={v1}, v2={v2}, origin={origin}")

        v1_len = Utils.dist(origin, v1)
        v2_len = Utils.dist(origin, v2)

        if v1_len > 0 and v2_len > 0:
            extend_distance = 10.0
            p1 = Utils.extend_point(origin, v1, extend_distance)
            p2 = Utils.extend_point(origin, v2, extend_distance)

            inside = Utils.point_in_triangle((qr_global_x, qr_global_y), origin, p1, p2)
            if inside:
                self.logger.warning(f"validate_floor_qr: QR {qr_value} is behind gap (inside detection triangle)")
                self.qr_rejected.append(qr_value)
                return False

        self.logger.warning(f"validate_floor_qr: QR {qr_value} accepted - in room")
        return True

    def _find_gap_qr(self) -> str:
        cv_image = self.drone.camera.get_cv_image()
        if cv_image is None:
            return None

        camera_width = cv_image.shape[1]
        min_qr_width = camera_width * self.CAMERA_QR_FRAME_WIDTH_FILTER

        detections = self.drone.camera.get_all_qr_codes()
        if not detections:
            return None

        best_data = None
        best_area = -1.0
        for data, pts, _ in detections:
            self.logger.warning(f'FOUND: {data}')
            if pts is None:
                continue
            try:
                if len(pts) == 0:
                    continue
            except Exception:
                if getattr(pts, "size", 0) == 0:
                    continue

            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            w = max(xs) - min(xs)
            h = max(ys) - min(ys)
            
            if w < min_qr_width:
                self.logger.warning(f'REJECTED: QR code width {w} is less than minimum {min_qr_width}')
                continue

            area = abs(w * h)
            self.logger.warning(f'AREA: {area}')
            if area > best_area:
                best_area = area
                best_data = data
                
        return best_data


    def _define_short(self) -> tuple:
        """
        Selects the shortest and simplest scan direction.

        - Rotates lidar at ±0°, ±45°, ±90° relative to scan yaw.
        - Chooses path with fewest turns; breaks ties by path length.

        Returns:
            tuple: Best lidar scan data (polygon, gaps, etc.).
        """
        init_angle = self.scan_yaw - self.drone.info_sens.get_yaw()
        init_angle = (init_angle + 180) % 360 - 180
        results = [self.drone.lidar.get_room_data(
            distance_from_wall=self.SCAN_DISTANCE_FROM_WALL,
            b_angle=angle,
            b_step=self.SCAN_STEP
        ) for angle in [
            init_angle, init_angle + 45, init_angle + 90,
            init_angle - 45, init_angle - 90
        ]]

        min_idx = -1
        for i, data in enumerate(results):
            if min_idx == -1:
                min_idx = i
            _, _, _, _, path = data
            _, _, _, _, min_path = results[min_idx]

            path_turns = Utils.count_path_turns(path)
            min_turns = Utils.count_path_turns(min_path)

            if path_turns < min_turns:
                min_idx = i
            elif path_turns == min_turns:
                if path.length < min_path.length:
                    min_idx = i

        return results[min_idx]

    def _move_to_next_gap(self):
        """
        Advances exploration to the next nearest unchecked gap.
        """
        unchecked_gaps = [(i, gap) for i, gap in enumerate(self.room_gaps) if not gap.checked]
        
        if not unchecked_gaps:
            self.logger.error("No more unchecked gaps. Rescanning.")
            gx, gy = self.room_path.coords[-1]
            safe_path = self._get_planner_path((gx, gy))
            self.drone.path = safe_path
            self.state = States.RESCAN
            return
        
        unchecked_gaps.sort(key=lambda x: x[1].dist_to_drone)
        self.gap_idx = unchecked_gaps[0][0]
        
        self.logger.info(f"Moving to nearest unchecked gap #{self.gap_idx} at distance {unchecked_gaps[0][1].dist_to_drone:.2f}m")
        self._add_gap_path(gap_index=self.gap_idx)
        self.state = States.GAP_MOVE

    def _get_planner_path(self, goal: tuple[float, float]) -> LineString:
        """
        Plans a safe path to a target point using polygon-based planning.

        - Uses SafePolygonPlanner with wall offset margin.
        - Starts from drone’s current global position.
        - Optionally sends path to visualizer.

        Args:
            goal (tuple): Target global coordinates (x, y).

        Returns:
            LineString: Planned safe path.
        """
        planner = SafePolygonPlanner(
            room_polygon=self.combined_poly,
            default_margin=self.PLANNER_WALL_OFFSET
        )
        position = self.drone.info_sens.position

        res_path = planner.find_path(
            start=(position.x, position.y),
            goal=goal
        )

        if self.drone.visualizer:
            vis_pp = GlobalLocal.path_to_local(res_path, self.scan_position.x, self.scan_position.y, self.scan_yaw)
            self.drone.visualizer.add_path(path=list(vis_pp.coords))

        return res_path

    def _add_gap_path(self, gap_index: int):
        """
        Plans and executes movement toward a specific gap.

        - Chooses best approach point inside room.
        - Computes turn angle for proper alignment.
        - Sends planned path to visualizer.
        - Commands drone to move and rotate toward the gap.

        Args:
            gap_index (int): Index of target gap in `room_gaps`.
        """
        gap = self.room_gaps[gap_index]
        self.logger.info(f"Approaching gap {gap_index}: center ({gap.center[0]:.2f}, {gap.center[1]:.2f})")

        point1, point2 = gap.find_approach_points(self.GAP_APPROACH_DIST)
        approach_p, farther_p = self._choose_approach_points(point1, point2)

        turn_angle = self._get_gap_turn_angle(approach_p, farther_p)
        self.cur_gap_safe_points = [approach_p, farther_p]

        safe_path = self._get_planner_path(approach_p)

        # Send path to visualizer
        if self.drone.visualizer and safe_path:
            vis_pp = GlobalLocal.path_to_local(safe_path, self.scan_position.x, self.scan_position.y, self.scan_yaw)
            self.drone.visualizer.add_path(
                list(vis_pp.coords),
                title=f"Path to gap {gap_index}",
                color='red'
            )

        self.drone.path = safe_path
        self.drone.rotate_to(degree=turn_angle)
        self.logger.warning(f"Gap {gap_index}: Flying to ({approach_p[0]:.2f}, {approach_p[1]:.2f})")

    def _choose_approach_points(self, point1: tuple, point2: tuple
        ) -> tuple[tuple[float, float], tuple[float, float]]:
        """
        Selects which side of the gap is accessible from current room.

        - If polygon exists, picks the approach point that lies inside.
        - Otherwise defaults to (point1, point2).

        Args:
            point1, point2 (tuple): Candidate entry points.

        Returns:
            tuple: (approach_point, farther_point)
        """
        if self.cur_poly:
            p1_inside = self.cur_poly.contains(Point(point1))
            p2_inside = self.cur_poly.contains(Point(point2))

            if p1_inside and not p2_inside:
                return point1, point2
            elif p2_inside and not p1_inside:
                return point2, point1

        return point1, point2

    def _get_gap_turn_angle(
            self, target_point: tuple[float, float], farther_point: tuple[float, float]
        ) -> float:
        """
        Calculates the yaw rotation needed to align with a gap.

        - Computes angle of doorway line.
        - Converts to relative yaw difference.
        - Normalizes to range [-180°, 180°].

        Args:
            target_point (tuple): Near-side gap point.
            farther_point (tuple): Far-side gap point.

        Returns:
            float: Relative rotation in degrees.
        """
        doorway_angle_enu = math.degrees(math.atan2(
            farther_point[1] - target_point[1],
            farther_point[0] - target_point[0]
        ))
        
        if self.drone.yaw_system and self.drone.yaw_system.lower() == 'enu':
            doorway_angle = (doorway_angle_enu + 360) % 360
            drone_angle = self.drone.info_sens.get_yaw(system='enu')
        else:
            doorway_angle = (90.0 - doorway_angle_enu + 360) % 360
            drone_angle = self.drone.info_sens.get_yaw()
        
        relative_angle = doorway_angle - drone_angle
        
        if relative_angle > 180:
            relative_angle -= 360
        elif relative_angle < -180:
            relative_angle += 360
        
        self.logger.info(f"Calculated rotation: from {drone_angle:.1f}° to {doorway_angle:.1f}°. Relative turn: {relative_angle:.1f}°")
        
        return relative_angle

    def _check_landing_qr(self):
        """
        Periodically checks the downward camera for target landing QR.

        - If target QR found, drone stops current movement.
        - If QR offset exists, aligns with its center before landing.
        - Otherwise, proceeds directly to landing state.
        """
        if self.landing_qr_found:
            return

        current_time = time()
        if current_time - self.last_landing_check < self.landing_check_interval:
            return

        self.last_landing_check = current_time
        target_code = "".join(self.qr_path)

        try:
            all_qr_data = self.drone.camera_down.get_all_qr_with_offsets()

            if not all_qr_data:
                self.logger.debug("No QR codes detected on floor")
                return

            self.logger.debug(f"Detected {len(all_qr_data)} QR codes: {[qr[0] for qr in all_qr_data]}")

            for qr_data, offset in all_qr_data:
                if qr_data == target_code:
                    self.logger.info(f"Target landing QR '{target_code}' FOUND!")
                    self.landing_qr_found = True

                    if offset and (abs(offset[0]) > 0.1 or abs(offset[1]) > 0.1):
                        self._move_to_qr_center(offset)
                        self.qr_lost_time = None
                        self.state = States.ALIGN_TO_LAND
                    else:
                        self.logger.info("QR is already centered, proceeding to land")
                        self.drone.height = 0.0
                        self.state = States.LANDING
                    return

            self.logger.debug(f"Target QR '{target_code}' not found among detected codes")

        except Exception as e:
            self.logger.error(f"Error checking landing QR: {e}")

    def _move_to_qr_center(self, offset):
        """
        Moves drone laterally to center above a QR code before landing.

        - Converts local offset into global coordinates.
        - Builds a correction path to the QR center.
        - Commands movement at alignment speed.

        If fails, defaults directly to landing.

        Args:
            offset (tuple): QR displacement (forward, right) in local frame.
        """
        try:
            pos = self.drone.info_sens.position
            yaw = self.drone.info_sens.get_yaw()

            global_offset_x, global_offset_y = GlobalLocal.to_global_offset(
                local_forward=offset[0],
                local_right=offset[1],
                yaw_deg=yaw
            )

            target_x = pos.x + global_offset_x
            target_y = pos.y + global_offset_y

            self.logger.info(f"Moving to QR center: current=({pos.x:.2f}, {pos.y:.2f}), "
                        f"target=({target_x:.2f}, {target_y:.2f}), "
                        f"offset=({global_offset_x:.2f}, {global_offset_y:.2f})")

            self.drone.path = Point(target_x, target_y)
        except Exception as e:
            self.logger.error(f"Error creating alignment path: {e}")
            self.drone.height = 0.0
            self.state = States.LANDING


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

    @staticmethod
    def count_path_turns(path: LineString, angle_threshold: float = 30.0) -> int:
        """
        Counts the number of turns (bends) in a path.

        - Uses angle between successive path segments.
        - Ignores very short segments.
        - Counts only turns larger than `angle_threshold`.

        Args:
            path (LineString): Path to evaluate.
            angle_threshold (float): Minimum angle (degrees) considered a turn.

        Returns:
            int: Number of turns.
        """
        if path.is_empty or len(path.coords) < 3:
            return 0

        coords = list(path.coords)
        turn_count = 0

        for i in range(1, len(coords) - 1):
            v1 = (coords[i][0] - coords[i-1][0], coords[i][1] - coords[i-1][1])
            v2 = (coords[i+1][0] - coords[i][0], coords[i+1][1] - coords[i][1])

            len1 = math.sqrt(v1[0]**2 + v1[1]**2)
            len2 = math.sqrt(v2[0]**2 + v2[1]**2)

            if len1 > 0.1 and len2 > 0.1: 
                cos_angle = (v1[0]*v2[0] + v1[1]*v2[1]) / (len1 * len2)
                cos_angle = max(-1, min(1, cos_angle))  # Clamp to [-1, 1]

                angle = math.degrees(math.acos(cos_angle))

                if angle > angle_threshold:
                    turn_count += 1

        return turn_count

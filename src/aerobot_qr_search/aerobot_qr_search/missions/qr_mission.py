#!/usr/bin/env python3

"""
QR code search mission for drone exploration.

Implements room scanning, gap navigation, QR detection, and landing procedures
for collecting QR code sequences in multi-room environments.
"""

from   enum import Enum
import math
import time

from   shapely.geometry import LineString

from   aerobot_qr_search.drone import Drone
from   aerobot_qr_search.global_local import GlobalLocal
from   aerobot_qr_search.mavros_lidar import Gap
from   aerobot_qr_search.missions.missions import Mission
from   aerobot_qr_search.pathfinder import VoronoiPlanner
from   aerobot_qr_search.waypoints import WayPoint


class QRMissionStatus(Enum):
    """Enumeration of QR mission states."""

    ROOM_SCAN = 1
    QR_FLOOR_SEARCH = 2
    MOVE_TO_GAP = 3
    MOVE_THROUGH_GAP = 4
    RESCAN_MOVING = 5
    FIND_LAND = 6
    ALIGN_TO_LAND = 7
    LANDING = 8


class QRMission(Mission):
    """QR code mission implementation for room exploration and navigation.

    Manages drone behavior for scanning rooms, detecting QR codes, navigating
    through gaps, and landing on target QR sequences.

    Attributes:
        FLIGHT_Z (int): Flight height for search operations.
        PATH_WAIT (float): Seconds to wait at each waypoint during room scan.
        B_WALL_DISTANCE (float): Distance from walls during boundary following.
        B_STEP (float): Step size for boundary following algorithm.
        B_WAYPOINT_DISTANCE (float): Spacing between waypoints in room scan.
        PLANNER_WALL_DIST (float): Safety margin for path planner.
        status (QRMissionStatus): Current mission state.
        scan_cartesian (list[tuple[float, float]]): Cartesian points from scan.
        room_gaps (list[Gap]): Detected room gaps.
        last_room_gaps (list[Gap]): Gaps from previous room.
        gap_idx (int): Current gap index being processed.
        room_waypoints (list[WayPoint]): Waypoints from room boundary.
        room_last_waypoint (WayPoint): Last waypoint in room boundary.
        safe_path_to_last (list[WayPoint]): Safe path to last waypoint.
        scan_position (object): Position during scan for coordinate conversion.
        scan_yaw_enu (float): Yaw during scan in ENU frame.
        is_rescan (bool): Flag indicating rescan operation.
        current_gap_approach_points (tuple): Approach points for current gap.
        gap_approach_distance (int): Distance for gap approach points.
        gaps_before_rescan (int): Number of gaps before rescan.
        gap_oriented (bool): Flag if drone is oriented to gap.
        gap_target_yaw (float): Target yaw for gap orientation.
        qr_bottom_value (str): Current floor QR value detected.
        qr_path (list[str]): Sequence of collected QR values.
        qr_detection_start_time (float): Start time for QR detection.
        gap_check_start_time (float): Start time for gap QR check.
        qr_check_interval (float): Interval for QR checks.
        last_qr_check_time (float): Time of last QR check.
        gap_qr_detections (list[str]): QR detections at current gap.
        gap_qr_by_idx (dict[int, str]): QR values by gap index.
        gap_qr_found_early (bool): Flag if target QR found early at gap.
        gap_waypoints_count (int): Number of waypoints for current gap.
        gap_final_waypoint_reached (bool): Flag if final gap waypoint reached.
        landing_qr_found (bool): Flag if landing QR detected.
        last_land_check (float): Time of last landing QR check.
        land_check_interval (float): Interval for landing QR checks.
    """

    FLIGHT_Z = 2  # Flight height for search
    PATH_WAIT = 0  # Seconds to wait on each waypoint of the roomscan's path
    B_WALL_DISTANCE = 1
    B_STEP = 1.5  # Step size for roomscan
    B_WAYPOINT_DISTANCE = 0.75  # Distance between roomscan waypoints
    PLANNER_WALL_DIST = 1.65

    def __init__(self, drone: Drone):
        """Initialize QR mission with drone reference.

        Args:
            drone (Drone): Drone instance for sensor and control access.
        """
        super().__init__(name="QR Code Mission", drone=drone)
        self.status: QRMissionStatus = None

        # Room data
        self.scan_cartesian: list[tuple[float, float]] = []
        self.room_gaps: list[Gap] = []
        self.last_room_gaps: list[Gap] = []
        self.gap_idx = None
        self.room_waypoints = []
        self.room_last_waypoint: WayPoint = None
        self.safe_path_to_last: list[WayPoint] = []

        # Scan position for coordinate conversion
        self.scan_position = None
        self.scan_yaw_enu = None
        self.is_rescan = False

        # Gap approach
        self.current_gap_approach_points = None
        self.gap_approach_distance = 2
        self.gaps_before_rescan = 0
        self.gap_oriented = False  # Flag to track if drone is oriented to gap
        self.gap_target_yaw = None

        # QR detection
        self.qr_bottom_value = None
        self.qr_path = []
        self.qr_detection_start_time = None
        self.gap_check_start_time = None
        self.qr_check_interval = 0.2
        self.last_qr_check_time = None
        self.gap_qr_detections = []
        self.gap_qr_by_idx: dict[int, str] = {}
        self.gap_qr_found_early = False
        self.gap_waypoints_count = 0  # Track how many waypoints for current gap to achieve
        self.gap_final_waypoint_reached = False

        # Landing
        self.landing_qr_found = False
        self.last_land_check = 0
        self.land_check_interval = 0.5

    # ==================== MAIN MISSION CALLBACKS ====================

    def on_mission_start(self):
        """Initialize mission with takeoff waypoints."""
        self.logger.info("Mission QR mission started")
        self._enable_enhanced_detection()
        self._add_takeoff_waypoint()
        self.status = QRMissionStatus.ROOM_SCAN
        super().on_mission_start()

    def on_setpoint_callback(self):
        """Called at 20Hz during mission execution."""
        # Clear stale QR detections every few seconds during floor search
        if self.status == QRMissionStatus.QR_FLOOR_SEARCH:
            if not hasattr(self, '_last_qr_clear_time'):
                self._last_qr_clear_time = time.time()
            if time.time() - self._last_qr_clear_time > 1.0:  # Clear every second
                # Force refresh of QR detection
                if self.drone.camera_down.last_qr_data:
                    qr_value = self.drone.camera_down.last_qr_data[0]
                    if qr_value and qr_value != self.qr_bottom_value:
                        # Process it now if it's new
                        if self._validate_floor_qr(qr_value):
                            self.qr_bottom_value = qr_value
                            self.qr_path.append(qr_value)
                            self.logger.info(f"Floor QR detected via periodic check: {qr_value}")
                            self.waypoints = []
                            self._start_gap_search(0)
                self._last_qr_clear_time = time.time()

        if self.status == QRMissionStatus.MOVE_TO_GAP:
            self._check_gap_qr()
        elif self.status == QRMissionStatus.FIND_LAND:
            self._check_landing_qr()

    def on_waypoint_reached(self, waypoint_index):
        """Process waypoint reached event based on current status.

        Args:
            waypoint_index (int): Index of the reached waypoint.
        """
        match self.status:
            case QRMissionStatus.ROOM_SCAN:
                self._process_on_room_scan(waypoint_index)
            case QRMissionStatus.QR_FLOOR_SEARCH:
                self._process_on_qr_floor_search(waypoint_index)
            case QRMissionStatus.MOVE_TO_GAP:
                self._process_on_move_to_gap(waypoint_index)
            case QRMissionStatus.MOVE_THROUGH_GAP:
                self._process_on_move_through_gap()
            case QRMissionStatus.RESCAN_MOVING:
                self._process_on_rescan_moving(waypoint_index)
            case QRMissionStatus.FIND_LAND:
                self._process_on_find_land(waypoint_index)
            case QRMissionStatus.ALIGN_TO_LAND:
                self._process_on_align_to_land(waypoint_index)
            case QRMissionStatus.LANDING:
                self._process_on_landing(waypoint_index)
            case _:
                self.logger.error(f"Unknown status: {self.status}")

    def on_mission_complete(self):
        """Called when mission completes."""
        self.logger.info('QR Mission completed')
        self._disable_enhanced_detection()
        super().on_mission_complete()

    # ==================== STATUS PROCESSORS ====================

    def _process_on_room_scan(self, wp_idx: int):
        """Scan room, detect gaps, and start floor search pattern.

        Args:
            wp_idx (int): Current waypoint index.
        """
        if not self.drone.is_stable():
            return
        if self.drone.visualizer:
            self.drone.visualizer.clear_paths()
        room_data = self._define_short_path()
        if not room_data:
            self._initiate_landing("Room scan failed")
            return
        prev_gaps_count = len(self.room_gaps)
        prev_waypoints_count = len(self.room_waypoints)
        self._process_room_data(room_data)
        new_gaps = len(self.room_gaps) - prev_gaps_count
        new_waypoints = len(self.room_waypoints) - prev_waypoints_count
        added_any = (new_gaps > 0) or (new_waypoints > 0)
        if self.is_rescan:
            self.is_rescan = False
            if not added_any:
                self.logger.info("No new gaps/waypoints found, performing fresh scan")
                self.status = QRMissionStatus.ROOM_SCAN
                return
            else:
                self.logger.info(f"New gaps({new_gaps})/waypoints({new_waypoints}) found, rescan complete")
        # Check if we have waypoints to execute
        if not self.waypoints or len(self.waypoints) == 0:
            # If no waypoints were added (all were duplicates), reset and try again
            self.logger.info("No waypoints to execute, resetting scan data")
            self._reset_scan_data()
            return

        if self.qr_bottom_value is not None:
            self._prepare_gap_approach(wp_idx)
        else:
            self.status = QRMissionStatus.QR_FLOOR_SEARCH

    def _process_on_qr_floor_search(self, wp_idx: int):
        """Search for QR code on floor during zigzag pattern.

        Args:
            wp_idx (int): Current waypoint index.
        """
        if self._is_search_complete(wp_idx):
            self._restart_room_scan()
        elif self._check_floor_qr_detected():
            self._start_gap_search(wp_idx)

    def _process_on_move_to_gap(self, wp_idx: int):
        """Process arrival at gap approach point.

        Args:
            wp_idx (int): Current waypoint index.
        """
        waypoints_for_gap = self.gap_waypoints_count
        current_wp_in_gap = wp_idx - (len(self.waypoints) - waypoints_for_gap)

        if current_wp_in_gap >= waypoints_for_gap - 1:
            # We're at the final waypoint
            self.gap_final_waypoint_reached = True
            self.logger.info(f"Reached final waypoint for gap {self.gap_idx}, waiting for QR...")
            if not self._is_gap_check_started():
                self._start_gap_check()
            if self._is_gap_check_complete():
                self._process_gap_check_result()
        else:
            self.logger.debug(f"Gap waypoint {current_wp_in_gap + 1}/{waypoints_for_gap}")

    def _process_on_move_through_gap(self):
        """Process movement through gap."""
        self._reset_room_data()
        if self._need_more_qr_codes():
            self._continue_exploration()
        else:
            self._start_landing_search()

    def _process_on_rescan_moving(self, wp_idx: int):
        """Process movement to rescan position.

        Args:
            wp_idx (int): Current waypoint index.
        """
        if wp_idx == self.get_waypoint_count() - 1:
            self.logger.info("Reached rescan position, starting new scan")
            self.status = QRMissionStatus.ROOM_SCAN

    def _process_on_find_land(self, wp_idx: int):
        """Process finding landing zone.

        Args:
            wp_idx (int): Current waypoint index.
        """
        if self.landing_qr_found:
            return
        if self._should_search_for_landing(wp_idx):
            self._search_landing_area()

    def _process_on_align_to_land(self, wp_idx: int):
        """Process alignment with landing QR.

        Args:
            wp_idx (int): Current waypoint index.
        """
        target_landing_code = ''.join(str(qr) for qr in self.qr_path)
        if self.drone.camera_down.is_qr_centered(threshold_percent=12.0, target_data=target_landing_code):
            self.logger.info("Target QR centered - landing")
            self._initiate_final_landing()
        else:
            data = self.drone.camera_down.get_qr_by_data(target_landing_code)
            if data:
                _, _, offset = data
                if offset:
                    self._add_offset_waypoint(offset_x=offset[0], offset_y=offset[1])

    def _process_on_landing(self, wp_idx: int):
        """Process landing.

        Args:
            wp_idx (int): Current waypoint index.
        """
        self.logger.info("Landing sequence complete - calling land service")
        self.drone.land_client.land()
        self.on_mission_complete()
        self.status = None

    # ==================== ROOM SCANNING ====================

    def _save_scan_position(self):
        """Save current position for coordinate conversion."""
        self.scan_position = self.drone.loc_pos_sensor.get_position()
        self.scan_yaw_enu = self.drone.imu_sensor.get_yaw_ENU()

    def _reset_scan_data(self):
        """Reset scan data for full rescan."""
        self._reset_room_data()
        position = self.drone.loc_pos_sensor.get_position()
        self.add_waypoint(waypoint=WayPoint(
            x=position.x,
            y=position.y,
            z=self.FLIGHT_Z,
            relative_yaw_deg=0.0,
            hold_time_seconds=1.0
        ))
        self.logger.info("Scan data reset for fresh scan")

    def _define_short_path(self) -> tuple:
        """Define short path for room explore.

        Returns:
            tuple: Room scan data including distances, angles, gaps, polygon, path, waypoints.
        """
        self._save_scan_position()
        init_angle = self.scan_yaw_enu - self.drone.imu_sensor.get_yaw_ENU()
        init_angle = (init_angle + 180) % 360 - 180
        results = [self.drone.lidar.get_room_data(
            scan_height=self.FLIGHT_Z,
            hold_time_seconds=self.PATH_WAIT,
            distance_from_wall=self.B_WALL_DISTANCE,
            b_angle=angle,
            b_step=self.B_STEP,
            waypoint_spacing=self.B_WAYPOINT_DISTANCE
        ) for angle in [init_angle, init_angle + 90]]
        min_idx = -1
        for i, data in enumerate(results):
            if min_idx == -1:
                min_idx = i
            _, _, _, _, _, waypoints = data
            _, _, _, _, _, min_waypoints = results[min_idx]
            if len(waypoints) < len(min_waypoints):
                min_idx = i
        return results[min_idx]

    def _process_room_data(self, room_data: tuple):
        """Process room scan data: gaps and waypoints.

        Args:
            room_data (tuple): Scan results including distances, angles, gaps, polygon, path, waypoints.
        """
        distances, angles, scaned_gaps, room_polygon, path, waypoints = room_data
        self.drone.visualizer.update_lidar(distances, angles, scaned_gaps, room_polygon, path, waypoints)
        self.room_ranges = distances
        self.room_angles = angles
        cartesians = GlobalLocal.get_cartesian_points(ranges=distances, angles=angles)
        self.scan_cartesian = []
        for cartesian in cartesians:
            x, y = cartesian
            self.scan_cartesian.append(
                GlobalLocal.local_to_global_at_position(
                    local_x=x, local_y=y,
                    position_x=self.scan_position.x, position_y=self.scan_position.y,
                    yaw_enu_deg=self.scan_yaw_enu
                )
            )
        yaw_enu = self.drone.imu_sensor.get_yaw_ENU()
        position = self.drone.loc_pos_sensor.get_position()
        waypoints = GlobalLocal.convert_waypoints_to_global(
            waypoints=waypoints, yaw_enu_deg=yaw_enu, position_xy=(position.x, position.y)
        )
        path, waypoints = self._define_begin_of_path(path, waypoints)
        # Process gaps
        self._update_room_gaps(scaned_gaps)
        # Process waypoints
        waypoints = self._update_room_waypoints(waypoints)

        # Send to visualizer if available (already done in lidar.get_room_data)
        # Data is automatically sent when get_room_data is called

    def _define_begin_of_path(self, path: LineString, waypoints: list[WayPoint]):
        """Define start and end of path.

        Args:
            path (LineString): Original path geometry.
            waypoints (list[WayPoint]): List of waypoints.

        Returns:
            tuple: Updated path and waypoints.
        """
        position = self.drone.loc_pos_sensor.get_position()
        start, end = waypoints[0], waypoints[-1]
        start_dist = start.dist_to(position.x, position.y, position.z)
        end_dist = end.dist_to(position.x, position.y, position.z)
        if start_dist > end_dist:
            waypoints = waypoints[::-1]
            path = path.reverse()
        return path, waypoints

    def _update_room_gaps(self, scaned_gaps: list[Gap]):
        """Update room gaps list with new detections.

        Args:
            scaned_gaps (list[Gap]): Newly scanned gaps in local coordinates.
        """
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
        if not self.room_gaps:
            self.gaps_before_rescan = 0
        else:
            self.gaps_before_rescan = len(self.room_gaps)
        for new_gap in gaps:
            if self._is_new_gap(new_gap):
                self.logger.info(f"New gap detected: {str(new_gap)}")
                self.room_gaps.append(new_gap)

    def _update_room_waypoints(self, waypoints: list[WayPoint]) -> list[WayPoint]:
        """Update room waypoints with new points.

        Args:
            waypoints (list[WayPoint]): New waypoints in global coordinates.

        Returns:
            list[WayPoint]: Updated waypoints list.
        """
        if self.room_last_waypoint is None:
            self._initialize_room_waypoints(waypoints)
        else:
            self._add_new_room_waypoints(waypoints)
        return waypoints

    def _initialize_room_waypoints(self, global_waypoints: list[WayPoint]):
        """Initialize room waypoints on first scan.

        Args:
            global_waypoints (list[WayPoint]): Initial global waypoints.
        """
        self.room_last_waypoint = global_waypoints[-1]
        self.room_waypoints = global_waypoints
        self.add_waypoints(global_waypoints)

    def _add_new_room_waypoints(self, global_waypoints: list[WayPoint]):
        """Add new waypoints to existing room path.

        Args:
            global_waypoints (list[WayPoint]): New global waypoints to add.
        """
        new_points = [wp for wp in global_waypoints if self._is_new_waypoint(wp)]
        if new_points:
            self.room_last_waypoint = new_points[-1]
            self.room_waypoints.extend(new_points)
            self.add_waypoints(new_points)
            for wp in new_points:
                self.logger.info(f"New waypoint detected: {str(wp)}")

    # ==================== QR DETECTION ====================

    def _check_gap_qr(self):
        """Check for QR at gap during approach."""
        if not self.gap_final_waypoint_reached:
            return
        self.logger.warning(str(self.gap_oriented))
        self.logger.warning(str(self.gap_target_yaw))
        if not self.gap_oriented:
            if self.gap_target_yaw is None:
                return
            current_yaw = self.drone.imu_sensor.get_yaw_ENU()
            yaw_error = abs(current_yaw - self.gap_target_yaw)
            if yaw_error > 180:
                yaw_error = 360 - yaw_error
            if yaw_error < 10.0:  # Within 10 degrees tolerance
                self.gap_oriented = True
                self.logger.info(f"Drone oriented to gap (yaw error: {yaw_error:.1f}°), starting QR scan")
            else:
                return
        if self.gap_check_start_time is None:
            return
        current_time = time.time()
        if self.last_qr_check_time is not None and (current_time - self.last_qr_check_time) < self.qr_check_interval:
            return
        self.last_qr_check_time = current_time
        try:
            cv_image = self.drone.camera.get_cv_image()
            if cv_image is None:
                return
            qr_data, _ = self.drone.camera.detect_qr(cv_image)
            if not qr_data or qr_data == '':
                return
            existing = self.gap_qr_by_idx.get(self.gap_idx)
            if existing == qr_data:
                return
            self.gap_qr_by_idx[self.gap_idx] = qr_data
            if qr_data not in self.gap_qr_detections:
                self.gap_qr_detections.append(qr_data)
            self.logger.warning(f'QR detected at gap #{self.gap_idx}: "{qr_data}" (bottom target={self.qr_bottom_value})')
            if qr_data == self.qr_bottom_value:
                self.gap_qr_found_early = True
                self.logger.warning("Target QR found - processing gap")
                self._process_gap_check_result()
        except Exception as e:
            self.logger.debug(f"QR detection error: {e}")

    def _check_landing_qr(self):
        """Check for landing QR code among all detected QRs."""
        if self.landing_qr_found:
            return
        current_time = time.time()
        if current_time - self.last_land_check < self.land_check_interval:
            return
        self.last_land_check = current_time
        target_landing_code = ''.join(str(qr) for qr in self.qr_path)
        all_qrs = self.drone.camera_down.get_all_qr_with_offsets()
        if not all_qrs:
            return
        self.logger.debug(f"Found {len(all_qrs)} QR codes on floor: {[qr[0] for qr in all_qrs]}")
        for qr_data, local_offset in all_qrs:
            if qr_data == target_landing_code:
                self.logger.info(f"Target landing QR '{target_landing_code}' found among {len(all_qrs)} codes!")
                self._handle_landing_qr_found(local_offset)
                return
        if all_qrs:
            self.logger.debug(f"QRs detected but no match for '{target_landing_code}'")

    def _handle_landing_qr_found(self, local_offset):
        """Handle detection of landing QR.

        Args:
            local_offset (tuple): Local offset to the QR.
        """
        self.landing_qr_found = True
        self.logger.info(f'Landing QR found')
        if not local_offset:
            return
        self.logger.info("Aborting current search path, switching to alignment")
        self.waypoints.clear()
        self.waypoints = []
        self._add_offset_waypoint(offset_x=local_offset[0], offset_y=local_offset[1])
        self.status = QRMissionStatus.ALIGN_TO_LAND

    def _add_offset_waypoint(self, offset_x: float, offset_y: float):
        """Add waypoint with offset for alignment.

        Args:
            offset_x (float): X offset in local frame.
            offset_y (float): Y offset in local frame.
        """
        position = self.drone.loc_pos_sensor.get_position()
        global_offset_x, global_offset_y = GlobalLocal.local_to_global_offset(
            offset_x, offset_y, self.drone.imu_sensor.get_yaw_ENU()
        )
        self.logger.info(f'CURRENT POSITION: {position}, OFFSET: {global_offset_x}, {global_offset_y}')
        self.logger.info(f'FINAL POSITION: {position.x + global_offset_x}, {position.y + global_offset_y}')
        align_waypoint = WayPoint(
            x=position.x + global_offset_x,
            y=position.y + global_offset_y,
            z=self.FLIGHT_Z,
            relative_yaw_deg=0.0,
            hold_time_seconds=1.0
        )
        self.add_waypoint(align_waypoint)

    def _check_floor_qr_detected(self):
        """Check if new QR detected on floor.

        Returns:
            bool: True if new valid QR detected, False otherwise.
        """
        if self.drone.camera_down.last_qr_data is None:
            return False

        qr_value = self.drone.camera_down.last_qr_data[0]
        if qr_value == '':
            return False

        # Check if it's a new QR
        if qr_value == self.qr_bottom_value:
            return False

        # Validate QR position
        if not self._validate_floor_qr(qr_value):
            self.logger.debug(f"QR '{qr_value}' failed validation")
            return False

        # New valid QR detected
        self.qr_bottom_value = qr_value
        self.qr_path.append(qr_value)
        self.logger.info(f"New floor QR detected: {qr_value}")

        # Clear the last_qr_data to avoid re-detection
        self.drone.camera_down.last_qr_data = None
        return True

    def _validate_floor_qr(self, qr_value: str) -> bool:
        """Decide if floor QR is inside current room.

        Rules:
        1) If QR is noticeably closer than nearest gap center => inside.
        2) Else if QR direction matches gap direction and QR is closer than that gap point => inside.
        3) Else do an occlusion (ray) test against lidar points: if any obstacle point lies near
            the segment drone->QR and is closer than QR -> consider QR outside/behind gap.
        4) Otherwise treat as outside.

        Args:
            qr_value (str): Detected QR value.

        Returns:
            bool: True if QR is inside room, False otherwise.
        """
        # get qr offset (forward, right) and compute global coord
        value, local_offset = self.drone.camera_down.get_qr_with_offset()
        if not local_offset:
            return True  # cannot decide -> accept conservatively
        # drone global position
        pos = self.drone.loc_pos_sensor.get_position()
        yaw = self.drone.imu_sensor.get_yaw_ENU()
        repair_coef = 1.35
        # compute QR global coordinates
        qr_off_x, qr_off_y = local_offset  # forward, right (local)
        qr_global_x, qr_global_y = GlobalLocal.local_to_global_offset(
            local_forward=qr_off_x * repair_coef,
            local_right=qr_off_y * repair_coef,
            yaw_enu_deg=yaw
        )
        qr_global_x += pos.x
        qr_global_y += pos.y
        # if no known gaps -> accept (no evidence it's behind one)
        if not self.room_gaps:
            self.logger.debug("No known gaps -> accepting QR as in-room")
            return True
        def vec_info(px, py):
            vx = px - pos.x
            vy = py - pos.y
            dist = math.hypot(vx, vy)
            ang = math.degrees(math.atan2(vy, vx))
            return vx, vy, dist, ang
        vx_qr, vy_qr, dist_qr, ang_qr = vec_info(qr_global_x, qr_global_y)
        nearest_gap = None
        min_gap_dist = float('inf')
        for g in self.room_gaps:
            try:
                gx, gy = g.center
            except Exception:
                gx, gy = getattr(g, 'x1', 0.0), getattr(g, 'y1', 0.0)
            d = math.hypot(gx - pos.x, gy - pos.y)
            if d < min_gap_dist:
                min_gap_dist = d
                nearest_gap = g
        if nearest_gap is None:
            self.logger.warning("No nearest gap found -> accepting QR")
            return True
        # prepare candidate points for gap: center + endpoints if available
        candidates = []
        candidates.append(nearest_gap.center)
        candidates.append((nearest_gap.x1, nearest_gap.y1))
        candidates.append((nearest_gap.x2, nearest_gap.y2))
        # thresholds (tune these)
        angle_thresh = 45.0          # degrees
        distance_margin = 0.25       # meters (QR must be this much closer than gap to be 'inside')
        occlusion_dist_thresh = 0.12 # meters: how close a lidar point must be to segment to count as blocking
        # Rule 1: if QR significantly closer than gap center -> accept
        if dist_qr + distance_margin < min_gap_dist:
            self.logger.warning(f"QR '{qr_value}' accepted. dist_qr={dist_qr:.2f} < gap_center={min_gap_dist:.2f}. Angles: ang_qr={math.degrees(math.atan2(vy_qr, vx_qr)):.1f}°, ang_gap={math.degrees(math.atan2(nearest_gap.y2 - nearest_gap.y1, nearest_gap.x2 - nearest_gap.x1)):.1f}°")
            return True
        # Rule 2: angle + distance check vs candidates (center/endpoints)
        for (gx, gy) in candidates:
            _, _, dist_gap_pt, ang_gap_pt = vec_info(gx, gy)
            # dot test: require same general hemisphere
            dot = vx_qr * (gx - pos.x) + vy_qr * (gy - pos.y)
            if dot <= 0:
                # roughly opposite direction -> skip this candidate
                continue
            # normalized angular difference to [-180, 180]
            diff = (ang_qr - ang_gap_pt + 180.0) % 360.0 - 180.0
            if abs(diff) <= angle_thresh and dist_qr + distance_margin < dist_gap_pt:
                self.logger.info(f"QR '{qr_value}' accepted by angle+distance: ang_diff={diff:.1f}°, dist_qr={dist_qr:.2f}, gap_pt={dist_gap_pt:.2f}")
                return True
        # fallback: cannot prove it's inside -> treat as outside
        self.logger.warning(f"QR '{qr_value}' likely OUTSIDE or behind a gap (dist_qr={dist_qr:.2f}, nearest gap dist={min_gap_dist:.2f}) Angles: ang_qr={math.degrees(math.atan2(vy_qr, vx_qr)):.1f}°, ang_gap={math.degrees(math.atan2(nearest_gap.y2 - nearest_gap.y1, nearest_gap.x2 - nearest_gap.x1)):.1f}°")
        return False

    # ==================== GAP NAVIGATION ====================

    def _prepare_gap_approach(self, wp_idx: int):
        """Prepare to approach detected gap.

        Args:
            wp_idx (int): Current waypoint index.
        """
        self.waypoints = []
        self._add_gap_waypoints(gap_index=self.gap_idx)
        self.status = QRMissionStatus.MOVE_TO_GAP

    def _start_gap_search(self, wp_idx: int):
        """Start searching gaps after QR detection.

        Args:
            wp_idx (int): Current waypoint index.
        """
        if self.gaps_before_rescan > 0 and len(self.room_gaps) > self.gaps_before_rescan:
            self.gap_idx = self.gaps_before_rescan
        else:
            self.gap_idx = 0
        self._add_gap_waypoints(self.gap_idx)
        self.status = QRMissionStatus.MOVE_TO_GAP
        self.logger.info(f'Floor QR detected: {self.qr_bottom_value}. Starting from gap #{self.gap_idx}')

    def _start_gap_check(self):
        """Start checking for QR at gap."""
        self.gap_check_start_time = time.time()
        self.last_qr_check_time = None
        self.gap_qr_detections = []
        self.gap_qr_by_idx[self.gap_idx] = None
        self.gap_qr_found_early = False
        self.logger.info(f"At gap {self.gap_idx}, waiting for orientation and checking QR")
        current_wp = self.waypoints[-1] if self.waypoints else None
        self.add_waypoint(WayPoint(
            x=current_wp.x if current_wp else 0,
            y=current_wp.y if current_wp else 0,
            z=current_wp.z if current_wp else self.FLIGHT_Z,
            relative_yaw_deg=0,  # No additional rotation
            hold_time_seconds=1
        ))

    def _process_gap_check_result(self):
        """Process result of gap QR check."""
        self.gap_check_start_time = None
        detected_for_gap = self.gap_qr_by_idx.get(self.gap_idx)
        self.logger.info(f"Gap check complete for #{self.gap_idx}, detected={detected_for_gap}, target_floor={self.qr_bottom_value}")
        if detected_for_gap and self.qr_bottom_value is not None and detected_for_gap == self.qr_bottom_value:
            self._fly_through_gap()
            return
        self._move_to_next_gap()

    def _fly_through_gap(self):
        """Fly through the current gap."""
        self.waypoints = []
        through_gap_wp = self.current_gap_approach_points[1]
        self.add_waypoint(through_gap_wp)
        self.status = QRMissionStatus.MOVE_THROUGH_GAP
        self.logger.info(f'Gap QR detected: {self.gap_qr_detections[-1]}. Moving through gap.')

    def _move_to_next_gap(self):
        """Move to next gap or rescan."""
        # Reset gap-specific flags
        self.gap_oriented = False
        self.gap_final_waypoint_reached = False
        self.gap_target_yaw = None

        self.gap_idx += 1
        if self.gap_idx >= len(self.room_gaps):
            self._start_rescan_movement()
        else:
            self._add_gap_waypoints(self.gap_idx)

    def _start_rescan_movement(self):
        """Start moving to rescan position."""
        self.logger.warning("All gaps checked. Moving to rescan position.")
        self.safe_path_to_last = self._create_safe_path_to_last(self.room_waypoints)
        if not self.safe_path_to_last:
            return
        self.is_rescan = True
        for wp in self.safe_path_to_last:
            self.add_waypoint(wp)
        self.status = QRMissionStatus.RESCAN_MOVING
        self.logger.info(f"Added {len(self.safe_path_to_last)} waypoints for safe movement")

    # ==================== LANDING ====================

    def _start_landing_search(self):
        """Start searching for landing zone."""
        self.waypoints = []
        self.status = QRMissionStatus.FIND_LAND

    def _search_landing_area(self):
        """Search area for landing QR."""
        self.logger.info("Searching for landing QR - scanning room")
        room_scan = self._define_short_path()
        if not room_scan:
            return
        distances, angles, scaned_gaps, room_polygon, path, waypoints = room_scan
        yaw_enu = self.drone.imu_sensor.get_yaw_ENU()
        position = self.drone.loc_pos_sensor.get_position()
        waypoints = GlobalLocal.convert_waypoints_to_global(
            waypoints=waypoints, yaw_enu_deg=yaw_enu, position_xy=(position.x, position.y)
        )
        waypoints = self.interpolate_waypoints(waypoints, interpolation_count=1)
        path, waypoints = self._define_begin_of_path(path, waypoints)

        # Visualization is handled by lidar.get_room_data()

        new_waypoints = [wp for wp in waypoints if self._is_new_waypoint(wp)]
        if new_waypoints:
            self.room_last_waypoint = new_waypoints[-1]
            self.add_waypoints(new_waypoints)
            self.logger.info(f"Added {len(new_waypoints)} search waypoints")

    def _initiate_landing(self, reason: str):
        """Initiate landing sequence.

        Args:
            reason (str): Reason for initiating landing.
        """
        self.logger.warning(f"{reason}. Landing.")
        self.add_waypoint(self._get_land_waypoint())
        self.status = QRMissionStatus.LANDING

    def _initiate_final_landing(self):
        """Initiate final landing on QR."""
        position = self.drone.loc_pos_sensor.get_position()
        land_waypoint = WayPoint(
            x=position.x,
            y=position.y,
            z=0.2,
            relative_yaw_deg=0.0,
            hold_time_seconds=1.0
        )
        self.waypoints = []
        self.add_waypoint(land_waypoint)
        self.status = QRMissionStatus.LANDING

    # ==================== STATE MANAGEMENT ====================

    def _reset_room_data(self):
        """Reset all room data after passing through gap."""
        self.last_room_gaps = self.room_gaps
        self.scan_cartesian = []
        self.room_gaps = []
        self.is_rescan = False
        self.gaps_before_rescan = 0
        self.room_last_waypoint = None
        self.room_waypoints = []
        self.safe_path_to_last = []
        self.gap_qr_by_idx.clear()
        self.qr_bottom_value = None
        self.drone.camera_down.last_qr_data = None
        self.drone.camera.last_qr_data = None

        # Clear paths in visualizer
        if self.drone.visualizer:
            self.drone.visualizer.clear_paths()

    def _continue_exploration(self):
        """Continue exploring after gap."""
        self.status = QRMissionStatus.ROOM_SCAN
        self.logger.info(f"Finished gap {self.gap_idx}. QR sequence: {self.qr_path}")

    def _restart_room_scan(self):
        """Restart room scanning."""
        self.logger.warning('All path points completed. Restarting scan')
        # Clear old waypoints to force fresh scan
        self.waypoints = []
        self._reset_scan_data()
        self.status = QRMissionStatus.ROOM_SCAN
        position = self.drone.loc_pos_sensor.get_position()
        self.add_waypoint(WayPoint(
            x=position.x,
            y=position.y,
            z=self.FLIGHT_Z,
            relative_yaw_deg=0.0,
            hold_time_seconds=1.0
        ))

    # ==================== HELPER METHODS ====================

    def _enable_enhanced_detection(self):
        """Enable enhanced QR detection."""
        self.drone.camera_down.enhance_search = True
        self.drone.camera_down.multidetect = True
        self.drone.camera.enhance_search = True

    def _disable_enhanced_detection(self):
        """Disable enhanced QR detection."""
        self.drone.camera_down.enhance_search = False
        self.drone.camera_down.multidetect = False
        self.drone.camera.enhance_search = False

    def _add_takeoff_waypoint(self):
        """Add initial takeoff waypoint."""
        self.add_waypoint(WayPoint(
            x=0, y=0, z=self.FLIGHT_Z,
            relative_yaw_deg=0, hold_time_seconds=1.0
        ))

    def _is_search_complete(self, wp_idx: int):
        """Check if floor search is complete.

        Args:
            wp_idx (int): Current waypoint index.

        Returns:
            bool: True if search complete, False otherwise.
        """
        return wp_idx == self.get_waypoint_count() - 1

    def _is_gap_check_started(self):
        """Check if gap check has started.

        Returns:
            bool: True if started, False otherwise.
        """
        return self.gap_check_start_time is not None

    def _is_gap_check_complete(self):
        """Check if gap check is complete.

        Returns:
            bool: True if complete, False otherwise.
        """
        if self.gap_idx > len(self.room_gaps) - 1:
            return False
        if self.gap_qr_found_early:
            return True
        detected_qr = self.gap_qr_by_idx.get(self.gap_idx)
        if detected_qr is not None and detected_qr != self.qr_bottom_value:
            self.logger.info(f"Wrong QR at gap {self.gap_idx}: {detected_qr} != {self.qr_bottom_value}, moving to next")
            return True
        return False

    def _gap_qr_matches(self):
        """Check if detected QR matches floor QR.

        Returns:
            bool: True if matches, False otherwise.
        """
        return (self.gap_qr_detections and
                self.gap_qr_detections[-1] == self.qr_bottom_value)

    def _need_more_qr_codes(self):
        """Check if need to find more QR codes.

        Returns:
            bool: True if more needed, False otherwise.
        """
        return len(self.qr_path) < 5

    def _should_search_for_landing(self, wp_idx: int):
        """Check if should search for landing area.

        Args:
            wp_idx (int): Current waypoint index.

        Returns:
            bool: True if should search, False otherwise.
        """
        return (not self.room_last_waypoint or
                self.waypoints[wp_idx] == self.room_last_waypoint)

    def _is_new_gap(self, new_gap: Gap):
        """Check if gap is new.

        Args:
            new_gap (Gap): Gap to check.

        Returns:
            bool: True if new, False if duplicate.
        """
        check_gaps = self.room_gaps[:self.gaps_before_rescan]
        if self.last_room_gaps:
            check_gaps.extend(self.last_room_gaps)
        for existing_gap in check_gaps:
            if new_gap.in_range(other=existing_gap, radius=1.75):
                return False
        return True

    def _is_new_waypoint(self, waypoint: WayPoint):
        """Check if waypoint is new.

        Args:
            waypoint (WayPoint): Waypoint to check.

        Returns:
            bool: True if new, False if duplicate.
        """
        for existing in self.room_waypoints:
            if waypoint.in_range(other=existing, radius=1.75, axes='xy'):
                return False
        return True

    # ==================== WAYPOINT UTILITIES ====================

    def _get_land_waypoint(self) -> WayPoint:
        """Create landing waypoint at current position.

        Returns:
            WayPoint: Landing waypoint.
        """
        position = self.drone.loc_pos_sensor.get_position()
        return WayPoint(
            x=position.x, y=position.y, z=0,
            relative_yaw_deg=0, hold_time_seconds=1
        )

    def _add_gap_waypoints(self, gap_index: int):
        """Add waypoints to approach gap.

        Args:
            gap_index (int): Index of gap to approach.
        """
        if gap_index >= len(self.room_gaps):
            self.logger.error(f"Gap index {gap_index} out of range")
            return
        gap = self.room_gaps[gap_index]
        self.logger.info(f"Approaching gap {gap_index}: center ({gap.center[0]:.2f}, {gap.center[1]:.2f})")

        point1, point2 = gap.find_approach_points(self.gap_approach_distance)
        target_point, farther_point = self._choose_approach_points(point1, point2)

        approach_waypoint = self._create_approach_waypoint(target_point, farther_point)
        planner = VoronoiPlanner(
            obstacle_points=self.scan_cartesian,
            safety_margin=self.PLANNER_WALL_DIST,
            sample_step=5
        )
        position = self.drone.loc_pos_sensor.get_position()
        start_waypoint = WayPoint(
            x=position.x, y=position.y, z=self.FLIGHT_Z,
            relative_yaw_deg=0.0, hold_time_seconds=1.0
        )
        path, waypoints = planner.find_path(
            start=start_waypoint,
            goal=approach_waypoint,
        )
        # Track gap waypoints count
        self.gap_waypoints_count = len(waypoints) if waypoints else 1
        self.gap_final_waypoint_reached = False
        self.gap_oriented = False
        self.logger.info(f"Gap path has {self.gap_waypoints_count} waypoints")
        # Send path to visualizer
        if self.drone.visualizer and path:
            self.drone.visualizer.add_path(
                path, waypoints,
                title=f"Path to gap {gap_index}",
                color='green'
        )
        self.logger.warning(f"PATH PLANNED WAYPOINTS ({len(waypoints)})")
        [self.logger.warning(str(waypoint)) for waypoint in waypoints]
        self.logger.warning(f"APPROACH WAYPOINT ({approach_waypoint})")
        if waypoints:
            waypoints = waypoints
            self.add_waypoints(waypoints)
        else:
            # Fallback to direct approach
            self.add_waypoint(approach_waypoint)
            self.gap_waypoints_count = 1

        self.current_gap_approach_points = (
            approach_waypoint,
            WayPoint(
                x=farther_point[0],
                y=farther_point[1],
                z=self.FLIGHT_Z,
                relative_yaw_deg=0.0,
                hold_time_seconds=1.0
            )
        )
        self.logger.warning(f"Gap {gap_index}: Flying to ({target_point[0]:.2f}, {target_point[1]:.2f})")

    def _choose_approach_points(self, point1, point2):
        """Choose closer and farther approach points.

        Args:
            point1 (tuple): First approach point.
            point2 (tuple): Second approach point.

        Returns:
            tuple: (closer_point, farther_point)
        """
        current_pos = self.drone.loc_pos_sensor.get_position()
        dist1 = math.sqrt((point1[0] - current_pos.x)**2 + (point1[1] - current_pos.y)**2)
        dist2 = math.sqrt((point2[0] - current_pos.x)**2 + (point2[1] - current_pos.y)**2)

        if dist1 <= dist2:
            return point1, point2
        else:
            return point2, point1

    def _create_approach_waypoint(self, target_point, farther_point):
        """Create waypoint for gap approach.

        Args:
            target_point (tuple): Target approach point.
            farther_point (tuple): Farther point for orientation.

        Returns:
            WayPoint: Approach waypoint with orientation.
        """
        doorway_angle = math.atan2(
            farther_point[1] - target_point[1],
            farther_point[0] - target_point[0]
        )
        doorway_angle = (math.degrees(doorway_angle) + 360) % 360
        self.gap_target_yaw = doorway_angle
        drone_angle = self.drone.imu_sensor.get_yaw_ENU()

        return WayPoint(
            x=target_point[0],
            y=target_point[1],
            z=self.FLIGHT_Z,
            relative_yaw_deg=drone_angle - doorway_angle,
            hold_time_seconds=1.0
        )

    def _create_safe_path_to_last(self, waypoints: list[WayPoint], hold_time: float = 1) -> list[WayPoint]:
        """Create safe path by averaging waypoint pairs.

        Args:
            waypoints (list[WayPoint]): Waypoints to create path from.
            hold_time (float, optional): Hold time for waypoints. Defaults to 1.

        Returns:
            list[WayPoint]: Safe path waypoints.
        """
        if not waypoints:
            return []
        planner = VoronoiPlanner(
            obstacle_points=self.scan_cartesian,
            safety_margin=self.PLANNER_WALL_DIST,
            sample_step=3
        )
        current_position = self.drone.loc_pos_sensor.get_position()
        start_waypoint = WayPoint(
            x=current_position.x,
            y=current_position.y,
            z=current_position.z,
            relative_yaw_deg=0.0,
            hold_time_seconds=0
        )
        last_waypoint = waypoints[-1]
        path, safe_waypoints = planner.find_path(
            start=start_waypoint,
            goal=last_waypoint,
        )
        if path and safe_waypoints and self.drone.visualizer:
            self.drone.visualizer.add_path(path=path, waypoints=safe_waypoints,)
        else:
            self.logger.error("Failed to find safe path using Voronoi planner. Using default path.")
            safe_waypoints = []
            for i in range(0, len(waypoints) - 1, 2):
                if i + 1 < len(waypoints):
                    wp1 = waypoints[i]
                    wp2 = waypoints[i + 1]
                    mid_wp = WayPoint(
                        x=(wp1.x + wp2.x) / 2,
                        y=(wp1.y + wp2.y) / 2,
                        z=(wp1.z + wp2.z) / 2,
                        relative_yaw_deg=0.0,
                        hold_time_seconds=hold_time
                    )
                    safe_waypoints.append(mid_wp)
        return safe_waypoints

    def interpolate_waypoints(self, waypoints: list[WayPoint], interpolation_count: int = 2) -> list[WayPoint]:
        """Add intermediate waypoints between even pairs.

        Args:
            waypoints (list[WayPoint]): Original waypoints.
            interpolation_count (int, optional): Number of intermediates per pair. Defaults to 2.

        Returns:
            list[WayPoint]: Interpolated waypoints list.
        """
        if len(waypoints) < 2:
            return waypoints

        interpolated = []

        for i in range(0, len(waypoints) - 1, 2):
            wp1 = waypoints[i]
            wp1.hold_time_seconds = 1.0
            interpolated.append(wp1)

            if i + 1 < len(waypoints):
                wp2 = waypoints[i + 1]
                wp2.hold_time_seconds = 1.0

                for j in range(1, interpolation_count + 1):
                    t = j / (interpolation_count + 1)
                    inter_wp = WayPoint(
                        x=wp1.x + (wp2.x - wp1.x) * t,
                        y=wp1.y + (wp2.y - wp1.y) * t,
                        z=wp1.z + (wp2.z - wp1.z) * t,
                        relative_yaw_deg=0.0,
                        hold_time_seconds=1.0
                    )
                    interpolated.append(inter_wp)

                interpolated.append(wp2)

        if len(waypoints) % 2 == 1:
            last_wp = waypoints[-1]
            last_wp.hold_time_seconds = 1.0
            interpolated.append(last_wp)

        return interpolated
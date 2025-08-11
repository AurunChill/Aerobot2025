import math
import time
from enum import Enum
from threading import Thread

from shapely.geometry import LineString

from aerobot_qr_search.missions.missions import Mission
from aerobot_qr_search.drone import Drone
from aerobot_qr_search.waypoints import WayPoint
from aerobot_qr_search.mavros_lidar import Gap
from aerobot_qr_search.global_local import GlobalLocal
from aerobot_qr_search.pathfinder import VoronoiPlanner


class QRMissionStatus(Enum):
    """QR code mission status"""
    ROOM_SCAN = 1
    QR_FLOOR_SEARCH = 2
    MOVE_TO_GAP = 3
    MOVE_THROUGH_GAP = 4
    RESCAN_MOVING = 5
    FIND_LAND = 6
    ALIGN_TO_LAND = 7
    LANDING = 8


class QRMission(Mission):
    """QR code mission for room exploration"""
    FLIGHT_Z = 2  # Flight height for search
    PATH_WAIT = 1.5 # Seconds to wait on each waypoint of the roomscan's path
    B_WALL_DISTANCE = 0.7
    B_STEP = 0.8 # Step size for roomscan
    B_WAYPOINT_DISTANCE = 0.5 # Distance between roomscan waypoints

    def __init__(self, drone: Drone):
        super().__init__(name="QR Code Mission", drone=drone)
        self.status: QRMissionStatus = None
        
        # Room data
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
        
        # QR detection
        self.qr_bottom_value = None
        self.qr_path = []
        self.qr_detection_start_time = None
        self.gap_check_start_time = None
        self.gap_check_duration = 4.0
        self.qr_check_interval = 0.2
        self.last_qr_check_time = None
        self.gap_qr_detections = []
        self.gap_qr_by_idx: dict[int, str] = {}
        
        # Landing
        self.landing_qr_found = False
        self.last_land_check = 0
        self.land_check_interval = 0.5

    # ==================== MAIN MISSION CALLBACKS ====================
    
    def on_mission_start(self):
        """Initialize mission with takeoff waypoints"""
        self.logger.info("Mission QR mission started")
        self._enable_enhanced_detection()
        self._add_takeoff_waypoint()
        # self.status = QRMissionStatus.ROOM_SCAN
    
    def on_setpoint_callback(self):
        """Called at 20Hz during mission execution"""
        if self.status == QRMissionStatus.MOVE_TO_GAP:
            self._check_gap_qr()
        elif self.status == QRMissionStatus.FIND_LAND:
            self._check_landing_qr()
    
    def on_waypoint_reached(self, waypoint_index):
        """Process waypoint reached event based on current status"""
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
        
        # self.logger.info(f"Current status: {self.status.name}")
    
    def on_mission_complete(self):
        """Called when mission completes"""
        self.logger.info('QR Mission completed')
        self._disable_enhanced_detection()

    # ==================== STATUS PROCESSORS ====================
    
    def _process_on_room_scan(self, wp_idx: int):
        """Scan room, detect gaps, and start floor search pattern"""
        if not self.drone.is_stable():
            return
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
            self.is_rescan = False  # reset flag (one-shot)
            if not added_any and self.room_waypoints:
                self.logger.info("Rescan yielded no new gaps/waypoints — reusing existing room_waypoints for QR search")
                self.waypoints = list(self.room_waypoints)
                self.status = QRMissionStatus.QR_FLOOR_SEARCH
                return
        if self.qr_bottom_value is not None:
            self._prepare_gap_approach(wp_idx)
        else:
            self.status = QRMissionStatus.QR_FLOOR_SEARCH

    def _process_on_qr_floor_search(self, wp_idx: int):
        """Search for QR code on floor during zigzag pattern"""
        if self._is_search_complete(wp_idx):
            self._restart_room_scan()
        elif self._check_floor_qr_detected():
            self._start_gap_search(wp_idx)
    
    def _process_on_move_to_gap(self, wp_idx: int):
        """Process arrival at gap approach point"""
        if not self._is_gap_check_started():
            self._start_gap_check()
            return
        if self._is_gap_check_complete():
            self._process_gap_check_result()
    
    def _process_on_move_through_gap(self):
        """Process movement through gap"""
        self._reset_room_data()
        if self._need_more_qr_codes():
            self._continue_exploration()
        else:
            self._start_landing_search()
    
    def _process_on_rescan_moving(self, wp_idx: int):
        """Process movement to rescan position"""
        if wp_idx == self.get_waypoint_count() - 1:
            self.logger.info("Reached rescan position, starting new scan")
            self.add_waypoint(self._get_hold_waypoint(duration=2.0))
            self.status = QRMissionStatus.ROOM_SCAN
    
    def _process_on_find_land(self, wp_idx: int):
        """Process finding landing zone"""
        if self.landing_qr_found:
            return
        if self._should_search_for_landing(wp_idx):
            self._search_landing_area()
    
    def _process_on_align_to_land(self, wp_idx: int):
        """Process alignment with landing QR"""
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
        """Process landing"""
        self.logger.info("Landing sequence complete - calling land service")
        self.drone.land_client.land()
        self.on_mission_complete()

    # ==================== ROOM SCANNING ====================
    
    def _save_scan_position(self):
        """Save current position for coordinate conversion"""
        self.scan_position = self.drone.loc_pos_sensor.get_position()
        self.scan_yaw_enu = self.drone.imu_sensor.get_yaw_ENU()

    def _define_short_path(self) -> tuple:
        """Define short path for room explore"""
        self._save_scan_position()
        init_angle = self.scan_yaw_enu - self.drone.imu_sensor.get_yaw_ENU()
        init_angle = (init_angle + 180) % 360 - 180
        results = [self.drone.lidar.get_room_data(
            scan_height=self.FLIGHT_Z,
            hold_time_seconds=self.PATH_WAIT,
            distance_from_wall=self.B_WALL_DISTANCE,
            b_angle = angle,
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
        """Process room scan data: gaps and waypoints"""
        distances, angles, scaned_gaps, _, path, waypoints = room_data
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
        # Visualize in separate thread
        Thread(
            target=self.drone.lidar.visualize_once,
            args=(distances, angles, scaned_gaps, path, waypoints)
        ).start()

    def _define_begin_of_path(self, path: LineString, waypoints: list[WayPoint]):
        """Define start and end of path"""
        position = self.drone.loc_pos_sensor.get_position()
        start, end = waypoints[0], waypoints[-1]
        start_dist = start.dist_to(position.x, position.y, position.z)
        end_dist = end.dist_to(position.x, position.y, position.z)
        if start_dist > end_dist:
            waypoints = waypoints[::-1]
            path = path.reverse()
        return path, waypoints
    
    def _update_room_gaps(self, scaned_gaps: list[Gap]):
        """Update room gaps list with new detections"""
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
        """Update room waypoints with new points"""
        if self.room_last_waypoint is None:
            self._initialize_room_waypoints(waypoints)
        else:
            self._add_new_room_waypoints(waypoints)
        return waypoints
    
    def _initialize_room_waypoints(self, global_waypoints: list[WayPoint]):
        """Initialize room waypoints on first scan"""
        self.safe_path_to_last = self._create_safe_path_to_last(waypoints=global_waypoints)
        self.room_last_waypoint = global_waypoints[-1]
        self.room_waypoints = global_waypoints
        self.add_waypoints(global_waypoints)
    
    def _add_new_room_waypoints(self, global_waypoints: list[WayPoint]):
        """Add new waypoints to existing room path"""
        new_points = [wp for wp in global_waypoints if self._is_new_waypoint(wp)]
        if new_points:
            self.safe_path_to_last = self._create_safe_path_to_last(waypoints=new_points)
            self.room_last_waypoint = new_points[-1]
            self.room_waypoints.extend(new_points)
            self.add_waypoints(new_points)
            for wp in new_points:
                self.logger.info(f"New waypoint detected: {str(wp)}")

    # ==================== QR DETECTION ====================
    
    def _check_gap_qr(self):
        """Check for QR at gap during approach — record detection for current gap index"""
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
            self.logger.info(f'QR detected at gap #{self.gap_idx}: "{qr_data}" (bottom target={self.qr_bottom_value})')
        except Exception as e:
            self.logger.debug(f"QR detection error: {e}")

    def _check_landing_qr(self):
        """Check for landing QR code among all detected QRs"""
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
        """Handle detection of landing QR"""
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
        """Check if new QR detected on floor"""
        if self.drone.camera_down.last_qr_data is None:
            return False
        qr_value = self.drone.camera_down.last_qr_data[0]
        if qr_value != '' and self.qr_bottom_value != qr_value:
            if not self._validate_floor_qr(qr_value):
                return False
            self.qr_bottom_value = qr_value
            self.qr_path.append(qr_value)
            return True
        return False

    def _validate_floor_qr(self, qr_value: str) -> bool:
        """Check if QR is in current room or behind a gap"""
        _, local_offset = self.drone.camera_down.get_qr_with_offset()
        if not local_offset:
            return True  
        position = self.drone.loc_pos_sensor.get_position()
        qr_global_x, qr_global_y = GlobalLocal.local_to_global_offset(
            local_offset[0], local_offset[1], self.drone.imu_sensor.get_yaw_ENU()
        )
        qr_global_x += position.x
        qr_global_y += position.y
        # Find the nearest gap to QR
        min_gap_distance = float('inf')
        for gap in self.room_gaps:
            gap_center_x, gap_center_y = gap.center
            gap_to_qr_dist = math.sqrt((gap_center_x - qr_global_x)**2 + 
                                    (gap_center_y - qr_global_y)**2)
            min_gap_distance = min(min_gap_distance, gap_to_qr_dist)
        # distance from QR to drone
        drone_to_qr_dist = math.sqrt((position.x - qr_global_x)**2 + 
                                    (position.y - qr_global_y)**2)
        # If gap closer than QR, ignore
        if min_gap_distance < drone_to_qr_dist:
            self.logger.warning(f"QR '{qr_value}' detected behind gap (gap_dist={min_gap_distance:.2f}, drone_dist={drone_to_qr_dist:.2f}), ignoring")
            return False
        return True

    # ==================== GAP NAVIGATION ====================
    
    def _prepare_gap_approach(self, wp_idx: int):
        """Prepare to approach detected gap"""
        self.waypoints = self.waypoints[:wp_idx + 1]
        self.add_waypoint(self._get_hold_waypoint(duration=1))
        self._add_gap_waypoint(gap_index=self.gap_idx)
        self.status = QRMissionStatus.MOVE_TO_GAP
    
    def _start_gap_search(self, wp_idx: int):
        """Start searching gaps after QR detection"""
        self.waypoints = self.waypoints[:wp_idx + 1]
        
        if self.gaps_before_rescan > 0 and len(self.room_gaps) > self.gaps_before_rescan:
            self.gap_idx = self.gaps_before_rescan
        else:
            self.gap_idx = 0
        
        self._add_gap_waypoint(self.gap_idx)
        self.status = QRMissionStatus.MOVE_TO_GAP
        self.logger.info(f'Floor QR detected: {self.qr_bottom_value}. Starting from gap #{self.gap_idx}')
    
    def _start_gap_check(self):
        """Start checking for QR at gap"""
        self.gap_check_start_time = time.time()
        self.last_qr_check_time = None
        self.gap_qr_detections = []
        self.gap_qr_by_idx[self.gap_idx] = None
        self.logger.info(f"Reached gap {self.gap_idx}, checking for QR for {self.gap_check_duration}s...")
        current_wp = self.waypoints[-1]
        self.add_waypoint(WayPoint(
            x=current_wp.x,
            y=current_wp.y,
            z=current_wp.z,
            relative_yaw_deg=0,
            hold_time_seconds=self.gap_check_duration
        ))
    
    def _process_gap_check_result(self):
        """Process result of gap QR check (uses detection tied to current gap_idx)"""
        self.gap_check_start_time = None
        detected_for_gap = self.gap_qr_by_idx.get(self.gap_idx)
        self.logger.info(f"Gap check complete for #{self.gap_idx}, detected={detected_for_gap}, target_floor={self.qr_bottom_value}")
        if detected_for_gap and self.qr_bottom_value is not None and detected_for_gap == self.qr_bottom_value:
            self._fly_through_gap()
            return
        self._move_to_next_gap()

    def _fly_through_gap(self):
        """Fly through the current gap"""
        self.waypoints = []
        through_gap_wp = self.current_gap_approach_points[1]
        self.add_waypoint(through_gap_wp)
        stabilization_wp = WayPoint(
            x=through_gap_wp.x, y=through_gap_wp.y, z=through_gap_wp.z,
            relative_yaw_deg=0, hold_time_seconds=1.0  
        )
        self.add_waypoint(stabilization_wp)
        self.status = QRMissionStatus.MOVE_THROUGH_GAP
        self.logger.info(f'Gap QR detected: {self.gap_qr_detections[-1]}. Moving through gap.')
    
    def _move_to_next_gap(self):
        """Move to next gap or rescan"""
        self.gap_idx += 1
        if self.gap_idx >= len(self.room_gaps):
            self._start_rescan_movement()
        else:
            self._add_gap_waypoint(self.gap_idx)
    
    def _start_rescan_movement(self):
        """Start moving to rescan position"""
        self.logger.warning("All gaps checked. Moving to rescan position.")
        if not self.safe_path_to_last:
            return
        self.is_rescan = True
        scan_ned = (90 - self.scan_yaw_enu) % 360
        relative_yaw = -((self.drone.imu_sensor.get_yaw_NED() - scan_ned + 180) % 360) - 180
        self.safe_path_to_last.insert(0, self._get_hold_waypoint(
            duration=3, relative_yaw_deg=relative_yaw
        ))
        for wp in self.safe_path_to_last:
            self.add_waypoint(wp)
        self.status = QRMissionStatus.RESCAN_MOVING
        self.logger.info(f"Added {len(self.safe_path_to_last)} waypoints for safe movement")

    # ==================== LANDING ====================
    
    def _start_landing_search(self):
        """Start searching for landing zone"""
        self.waypoints = []
        self.add_waypoints(self._get_hold_waypoint(duration=2.5) * 2)
        self.status = QRMissionStatus.FIND_LAND
    
    def _search_landing_area(self):
        """Search area for landing QR"""
        self.logger.info("Searching for landing QR - scanning room")
        room_scan = self._define_short_path()
        if not room_scan:
            return
        distances, angles, scaned_gaps, _, path, waypoints = room_scan
        yaw_enu = self.drone.imu_sensor.get_yaw_ENU()
        position = self.drone.loc_pos_sensor.get_position()
        waypoints = GlobalLocal.convert_waypoints_to_global(
            waypoints=waypoints, yaw_enu_deg=yaw_enu, position_xy=(position.x, position.y)
        )
        waypoints = self.interpolate_waypoints(waypoints, interpolation_count=1)
        path, waypoints = self._define_begin_of_path(path, waypoints)
        Thread(
            target=self.drone.lidar.visualize_once,
            args=(distances, angles, scaned_gaps, path, waypoints)
        ).start()
        new_waypoints = [wp for wp in waypoints if self._is_new_waypoint(wp)]
        if new_waypoints:
            self.room_last_waypoint = new_waypoints[-1]
            self.add_waypoints(new_waypoints)
            self.logger.info(f"Added {len(new_waypoints)} search waypoints")
    
    def _initiate_landing(self, reason: str):
        """Initiate landing sequence"""
        self.logger.warning(f"{reason}. Landing.")
        self.add_waypoint(self._get_land_waypoint())
        self.status = QRMissionStatus.LANDING
    
    def _initiate_final_landing(self):
        """Initiate final landing on QR"""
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
        """Reset all room data after passing through gap"""
        self.last_room_gaps = self.room_gaps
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
    
    def _continue_exploration(self):
        """Continue exploring after gap"""
        self.add_waypoints(self._get_hold_waypoint(duration=2.5) * 2)
        self.status = QRMissionStatus.ROOM_SCAN
        self.logger.info(f"Finished gap {self.gap_idx}. QR sequence: {self.qr_path}")
    
    def _restart_room_scan(self):
        """Restart room scanning"""
        self.logger.warning('All path points completed. Scanning again')
        relative_yaw = -((self.drone.imu_sensor.get_yaw_NED() + 180) % 360) - 180
        self.add_waypoint(self._get_hold_waypoint(duration=2, relative_yaw_deg=relative_yaw))
        self.status = QRMissionStatus.ROOM_SCAN

    # ==================== HELPER METHODS ====================
    
    def _enable_enhanced_detection(self):
        """Enable enhanced QR detection"""
        self.drone.camera_down.enhance_search = True
        self.drone.camera_down.multidetect = True
        self.drone.camera.enhance_search = True
    
    def _disable_enhanced_detection(self):
        """Disable enhanced QR detection"""
        self.drone.camera_down.enhance_search = False
        self.drone.camera_down.multidetect = False
        self.drone.camera.enhance_search = False
    
    def _add_takeoff_waypoint(self):
        """Add initial takeoff waypoint"""
        self.add_waypoint(WayPoint(
            x=0, y=0, z=self.FLIGHT_Z,
            relative_yaw_deg=0, hold_time_seconds=1.0
        ))
    
    def _is_search_complete(self, wp_idx: int):
        """Check if floor search is complete"""
        return wp_idx == self.get_waypoint_count() - 1
    
    def _is_gap_check_started(self):
        """Check if gap check has started"""
        return self.gap_check_start_time is not None
    
    def _is_gap_check_complete(self):
        """Check if gap check time has elapsed"""
        if self.gap_idx > len(self.room_gaps) - 1:
            return False
        elapsed = time.time() - self.gap_check_start_time
        return elapsed >= self.gap_check_duration
    
    def _gap_qr_matches(self):
        """Check if detected QR matches floor QR"""
        return (self.gap_qr_detections and 
                self.gap_qr_detections[-1] == self.qr_bottom_value)
    
    def _need_more_qr_codes(self):
        """Check if need to find more QR codes"""
        return len(self.qr_path) < 5
    
    def _should_search_for_landing(self, wp_idx: int):
        """Check if should search for landing area"""
        return (not self.room_last_waypoint or 
                self.waypoints[wp_idx] == self.room_last_waypoint)
    
    def _is_new_gap(self, new_gap: Gap):
        """Check if gap is new"""
        check_gaps = self.room_gaps[:self.gaps_before_rescan]
        if self.last_room_gaps:
            check_gaps.extend(self.last_room_gaps)
        for existing_gap in check_gaps:
            if new_gap.in_range(other=existing_gap, radius=1.75):
                return False
        return True
    
    def _is_new_waypoint(self, waypoint: WayPoint):
        """Check if waypoint is new"""
        for existing in self.room_waypoints:
            if waypoint.in_range(other=existing, radius=1.75, axes='xy'):
                return False
        return True

    # ==================== WAYPOINT UTILITIES ====================
    
    def _get_hold_waypoint(self, duration: float, relative_yaw_deg: float = 0) -> WayPoint:
        """Create hold waypoint at current position"""
        position = self.drone.loc_pos_sensor.get_position()
        return WayPoint(
            x=position.x, y=position.y, z=self.FLIGHT_Z,
            relative_yaw_deg=relative_yaw_deg, hold_time_seconds=duration
        )
    
    def _get_land_waypoint(self) -> WayPoint:
        """Create landing waypoint at current position"""
        position = self.drone.loc_pos_sensor.get_position()
        return WayPoint(
            x=position.x, y=position.y, z=0,
            relative_yaw_deg=0, hold_time_seconds=1
        )
    
    def _add_gap_waypoint(self, gap_index: int):
        """Add waypoints to approach gap"""
        if gap_index >= len(self.room_gaps):
            self.logger.error(f"Gap index {gap_index} out of range")
            return
        
        gap = self.room_gaps[gap_index]
        self.logger.info(f"Approaching gap {gap_index}: center ({gap.center[0]:.2f}, {gap.center[1]:.2f})")
        
        point1, point2 = gap.find_approach_points(self.gap_approach_distance)
        target_point, farther_point = self._choose_approach_points(point1, point2)
        
        approach_waypoint = self._create_approach_waypoint(target_point, farther_point)
        self.add_waypoint(approach_waypoint)
        
        self.current_gap_approach_points = (
            approach_waypoint,
            WayPoint(
                x=farther_point[0], y=farther_point[1], z=self.FLIGHT_Z,
                relative_yaw_deg=0.0, hold_time_seconds=1.0
            )
        )
        
        self.logger.info(f"Gap {gap_index}: Flying to ({target_point[0]:.2f}, {target_point[1]:.2f})")
    
    def _choose_approach_points(self, point1, point2):
        """Choose closer and farther approach points"""
        current_pos = self.drone.loc_pos_sensor.get_position()
        dist1 = math.sqrt((point1[0] - current_pos.x)**2 + (point1[1] - current_pos.y)**2)
        dist2 = math.sqrt((point2[0] - current_pos.x)**2 + (point2[1] - current_pos.y)**2)
        
        if dist1 <= dist2:
            return point1, point2
        else:
            return point2, point1
    
    def _create_approach_waypoint(self, target_point, farther_point):
        """Create waypoint for gap approach"""
        doorway_angle = math.atan2(
            farther_point[1] - target_point[1],
            farther_point[0] - target_point[0]
        )
        doorway_angle = (math.degrees(doorway_angle) + 360) % 360
        drone_angle = self.drone.imu_sensor.get_yaw_ENU()
        
        return WayPoint(
            x=target_point[0],
            y=target_point[1],
            z=self.FLIGHT_Z,
            relative_yaw_deg=drone_angle - doorway_angle,
            hold_time_seconds=1.0
        )
    
    def _create_safe_path_to_last(self, waypoints: list[WayPoint], hold_time: float = 1) -> list[WayPoint]:
        """Create safe path by averaging waypoint pairs"""
        if not waypoints:
            return []
        planner = VoronoiPlanner(
            obstacle_points=waypoints, 
            safety_margin=self.B_WALL_DISTANCE,
            sample_step=5
        )
        current_position = self.drone.loc_pos_sensor.get_position()
        start_waypoint = WayPoint(
            x=current_position.x,
            y=current_position.y,
            z=current_position.z,
            relative_yaw_deg=0.0,
            hold_time_seconds=0
        )
        path, safe_waypoints = planner.find_path(
            start=start_waypoint,
            goal=waypoints[-1],
            num_waypoints=5
        )
        if path and safe_waypoints:
            planner.visualize_path_threaded(path=path, waypoints=safe_waypoints)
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
        """Add intermediate waypoints between even pairs"""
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
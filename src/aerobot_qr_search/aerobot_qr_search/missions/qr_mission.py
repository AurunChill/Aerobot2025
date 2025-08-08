import math
import time
from enum import Enum
from threading import Thread

from aerobot_qr_search.missions.missions import Mission
from aerobot_qr_search.drone import Drone
from aerobot_qr_search.waypoints import WayPoint
from aerobot_qr_search.mavros_lidar import Gap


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

    def __init__(self, drone: Drone):
        super().__init__(name="QR Code Mission", drone=drone)
        self.status: QRMissionStatus = None
        self.takeoff_point = WayPoint(x=0.0, y=0.0, z=self.FLIGHT_Z, relative_yaw_deg=0.0, hold_time_seconds=1.0)
        # Store room gaps
        self.room_gaps: list[Gap] = []
        self.gap_idx = None
        # Store room waypoints
        self.room_waypoints = []
        self.room_last_waypoint: WayPoint = None
        self.safe_path_to_last: list[WayPoint] = []
        # Store scan position and orientation for converting local gaps to global
        self.scan_position = None
        self.scan_yaw_enu = None
        self.current_gap_approach_points = None
        self.gap_approach_distance = 2
        self.gaps_before_rescan = 0
        # QR detection control
        self.qr_bottom_value = None
        self.qr_path = []
        self.qr_detection_start_time = None
        self.gap_check_start_time = None
        self.gap_check_duration = 3.0
        self.qr_check_interval = 0.2
        self.last_qr_check_time = None
        self.gap_qr_detections = []
        # Landing control
        self.landing_qr_found = False
        self.last_land_check = 0
        self.land_check_interval = 0.5  # Check every 500ms for landing QR
        # Enable enhanced detection for bottom camera
        self.bottom_cam_enhanced = False

    def on_mission_start(self):
        """Initialize mission with takeoff waypoints"""
        # Enable enhanced detection for bottom camera
        self.drone.camera_down.enhance_search = True
        self.drone.camera_down.multidetect = True
        self.bottom_cam_enhanced = True
        self.logger.info("Enhanced QR detection enabled for bottom camera")
        # Initial takeoff
        self.add_waypoints(waypoints=[self.takeoff_point, self.takeoff_point])
        # Start with finding landing zone
        self.status = QRMissionStatus.ROOM_SCAN
        
    def on_setpoint_callback(self):
        """Called at 20Hz during mission execution"""
        if self.status == QRMissionStatus.MOVE_TO_GAP and self.gap_check_start_time is not None:
            current_time = time.time()
            if (self.last_qr_check_time is None or 
                current_time - self.last_qr_check_time >= self.qr_check_interval):
                self.last_qr_check_time = current_time
                try:
                    cv_image = self.drone.camera.get_cv_image()
                    if cv_image is not None:
                        qr_data, _ = self.drone.camera.detect_qr(cv_image)
                        if qr_data and qr_data != '':
                            if qr_data not in self.gap_qr_detections:
                                self.gap_qr_detections.append(qr_data)
                                self.logger.info(f'QR detected at gap: "{qr_data}"')
                except Exception as e:
                    self.logger.debug(f"QR detection error: {e}")
        elif self.status == QRMissionStatus.FIND_LAND and not self.landing_qr_found:
            current_time = time.time()
            if current_time - self.last_land_check > self.land_check_interval:
                self.last_land_check = current_time
                # Get QR with offset in LOCAL coordinates
                qr_data, local_offset = self.drone.camera_down.get_qr_with_offset()
                # Generate target code from path
                target_landing_code = ''.join(str(qr) for qr in self.qr_path)
                if qr_data == target_landing_code:
                    self.landing_qr_found = True
                    self.logger.info(f'Landing QR found: "{qr_data}"')
                    if local_offset:
                        self.logger.info("Aborting current search path, switching to alignment")
                        self.waypoints.clear()
                        position = self.drone.loc_pos_sensor.get_position()
                        # Convert local offset to global
                        # local_offset is (forward, right) in drone frame
                        global_offset_x, global_offset_y = self.local_to_global_offset(
                            local_offset[0], local_offset[1]
                        )
                        # Apply soft coefficient to avoid overshooting
                        soft_coef = 0.85
                        global_offset_x *= soft_coef
                        global_offset_y *= soft_coef
                        self.logger.info(f"CURRENT POSITION: ({position.x:.2f}, {position.y:.2f}, {position.z:.2f})")
                        self.logger.info(f"LOCAL OFFSET: forward={local_offset[0]:.2f}m, right={local_offset[1]:.2f}m")
                        self.logger.info(f"GLOBAL OFFSET: x={global_offset_x:.2f}m, y={global_offset_y:.2f}m")
                        self.logger.info(f"DRONE YAW: {self.drone.imu_sensor.get_yaw_ENU():.1f}° (ENU)")
                        align_waypoint = WayPoint(
                            x=position.x + global_offset_x,
                            y=position.y + global_offset_y,
                            z=self.FLIGHT_Z,
                            relative_yaw_deg=0.0,
                            hold_time_seconds=2.0
                        )
                        self.add_waypoint(align_waypoint)
                        self.logger.info(f"Target position: ({align_waypoint.x:.2f}, {align_waypoint.y:.2f}, {align_waypoint.z:.2f})")
                        self.status = QRMissionStatus.ALIGN_TO_LAND

    def on_waypoint_reached(self, waypoint_index):
        """Process waypoint reached event based on current status"""
        match self.status:
            case QRMissionStatus.ROOM_SCAN:
                self._process_on_room_scan(wp_idx=waypoint_index)
            case QRMissionStatus.QR_FLOOR_SEARCH:
                self._process_on_qr_floor_search(wp_idx=waypoint_index)
            case QRMissionStatus.MOVE_TO_GAP:
                self._process_on_move_to_gap(wp_idx=waypoint_index)
            case QRMissionStatus.MOVE_THROUGH_GAP:
                self._process_on_move_through_gap()
            case QRMissionStatus.RESCAN_MOVING:
                self._process_on_rescan_moving(wp_idx=waypoint_index)
            case QRMissionStatus.FIND_LAND:
                self._process_on_find_land(wp_idx=waypoint_index)
            case QRMissionStatus.ALIGN_TO_LAND:
                self._process_on_align_to_land(wp_idx=waypoint_index)
            case QRMissionStatus.LANDING:
                self._process_on_landing(wp_idx=waypoint_index)
            case _:
                self.logger.error(f"Unknown status: {self.status}")
        self.logger.info("Current status: " + str(self.status.name))

    def _process_on_room_scan(self, wp_idx: int):
        """Scan room, detect gaps, and start floor search pattern"""
        # Store current position and orientation for coordinate conversion
        self.scan_position = self.drone.loc_pos_sensor.get_position()
        self.scan_yaw_enu = self.drone.imu_sensor.get_yaw_ENU()
        # Get room scan data
        room_scan = self.drone.lidar.get_room_data(
            scan_height=self.FLIGHT_Z,
            hold_time_seconds=1.5,
            distance_from_wall=1.25,
        )
        if room_scan:
            distances, angles, scaned_gaps, _, path, waypoints = room_scan
            Thread(
                target=self.drone.lidar.visualize_once, 
                args=(distances, angles, scaned_gaps, path, waypoints)
            ).start()
            # Convert gaps to global coordinates
            gaps: list[Gap] = []
            for gap in scaned_gaps:
                global_x1, global_y1 = self._local_to_global_at_scan(gap.x1, gap.y1)
                global_x2, global_y2 = self._local_to_global_at_scan(gap.x2, gap.y2)
                gaps.append(Gap(
                    x1=global_x1, y1=global_y1,
                    x2=global_x2, y2=global_y2,
                    start_idx=gap.start_idx, end_idx=gap.end_idx
                ))
            # Process gaps
            is_new_gaps = False
            if not self.room_gaps:
                self.room_gaps, self.gaps_before_rescan = gaps, 0
            else:
                self.gaps_before_rescan = len(self.room_gaps)
                for new_gap in gaps:
                    is_new = True
                    for existing_gap in self.room_gaps:
                        if new_gap.in_range(other=existing_gap, radius=1.75):
                            is_new = False
                            break
                    if is_new:
                        is_new_gaps = True
                        self.logger.info(f"New gap detected: {str(new_gap)}")
                        self.room_gaps.append(new_gap)
            # Convert waypoints to global and add
            global_waypoints = self.drone.convert_waypoints_to_global(waypoints=waypoints)
            if self.room_last_waypoint is None:
                self.safe_path_to_last = self._create_safe_path_to_last(waypoints=global_waypoints)
                self.room_last_waypoint = global_waypoints[-1]
                self.room_waypoints = global_waypoints
                self.add_waypoints(global_waypoints)
            else:
                add_points = []
                for new_point in global_waypoints:
                    is_new = True
                    for old_point in self.room_waypoints:
                        if new_point.in_range(other=old_point, radius=1.75, axes='xy'):
                            is_new = False
                            break
                    if is_new:
                        self.logger.info(f"New waypoint detected: {str(new_point)}")
                        add_points.append(new_point)
                if add_points:
                    self.safe_path_to_last = self._create_safe_path_to_last(waypoints=add_points)
                    self.room_last_waypoint = add_points[-1]
                    self.room_waypoints.extend(add_points)
                    self.add_waypoints(add_points)
            if self.qr_bottom_value is not None and is_new_gaps:
                self.waypoints = self.waypoints[:wp_idx + 1]
                self.add_waypoint(self._get_hold_waypoint(duration=1))
                self._add_gap_waypoint(gap_index=self.gap_idx)
                self.status = QRMissionStatus.MOVE_TO_GAP
            else:
                self.status = QRMissionStatus.QR_FLOOR_SEARCH
        else:
            self.logger.warning("Room scan failed. Landing.")
            self.add_waypoint(self._get_land_waypoint())
            self.status = QRMissionStatus.LANDING

    def _process_on_qr_floor_search(self, wp_idx: int):
        """Search for QR code on floor during zigzag pattern"""
        # Check if we've completed the search pattern
        if wp_idx == self.get_waypoint_count() - 1:
            self.logger.warning('All path points completed. Scanning again')
            relative_yaw = -((self.drone.imu_sensor.get_yaw_NED() + 180) % 360) - 180
            self.add_waypoint(self._get_hold_waypoint(duration=2, relative_yaw_deg=relative_yaw))
            self.status = QRMissionStatus.ROOM_SCAN
        # Check for QR code detection on bottom camera
        elif self.drone.camera_down.last_qr_data is not None:
            qr_value = self.drone.camera_down.last_qr_data[0]
            if qr_value != '' and self.qr_bottom_value != qr_value:
                self.qr_bottom_value = qr_value
                self.qr_path.append(qr_value)
                self.waypoints = self.waypoints[:wp_idx + 1]
                if self.gaps_before_rescan > 0 and len(self.room_gaps) > self.gaps_before_rescan:
                    self.gap_idx = self.gaps_before_rescan
                else:
                    self.gap_idx = 0
                self._add_gap_waypoint(self.gap_idx)
                self.status = QRMissionStatus.MOVE_TO_GAP
                self.logger.info(f'Floor QR detected: {qr_value}. Starting from gap #{self.gap_idx}')

    def _process_on_move_to_gap(self, wp_idx: int):
        """Process arrival at gap approach point"""
        if self.gap_check_start_time is None:
            self.gap_check_start_time = time.time()
            self.last_qr_check_time = None
            self.gap_qr_detections = []
            self.logger.info(f"Reached gap {self.gap_idx}, checking for QR for {self.gap_check_duration}s...")
            current_wp = self.waypoints[-1]
            self.add_waypoint(WayPoint(
                x=current_wp.x,
                y=current_wp.y,
                z=current_wp.z,
                relative_yaw_deg=0,
                hold_time_seconds=self.gap_check_duration
            ))
            return
        if self.gap_idx <= len(self.room_gaps) - 1:
            elapsed = time.time() - self.gap_check_start_time
            if elapsed >= self.gap_check_duration:
                self.gap_check_start_time = None
                if self.gap_qr_detections:
                    qr_value = self.gap_qr_detections[-1]
                    if qr_value == self.qr_bottom_value:
                        self.waypoints = []
                        self.add_waypoints([self.current_gap_approach_points[1] for _ in range(2)])
                        self.status = QRMissionStatus.MOVE_THROUGH_GAP
                        self.logger.info(f'Gap QR detected: {qr_value}. Moving through gap.')
                        return
                # Move to next gap
                self.gap_idx += 1
                if self.gap_idx >= len(self.room_gaps):
                    self.logger.warning("All gaps checked. Moving to rescan position.")
                    if self.safe_path_to_last:
                        scan_ned = (90 - self.scan_yaw_enu) % 360
                        relative_yaw = -((self.drone.imu_sensor.get_yaw_NED() - scan_ned + 180) % 360) - 180
                        self.safe_path_to_last.insert(0, (self._get_hold_waypoint(
                            duration=3, relative_yaw_deg=relative_yaw
                        )))
                        for wp in self.safe_path_to_last:
                            self.add_waypoint(wp)
                        self.status = QRMissionStatus.RESCAN_MOVING
                        self.logger.info(f"Added {len(self.safe_path_to_last)} waypoints for safe movement")
                else:
                    self._add_gap_waypoint(self.gap_idx)

    def _process_on_move_through_gap(self):
        """Process movement through gap"""
        self.room_gaps = []
        self.gaps_before_rescan = 0
        self.room_last_waypoint = None
        self.room_waypoints = []
        self.safe_path_to_last = []
        self.qr_bottom_value = None
        self.drone.camera_down.last_qr_data = None
        self.drone.camera.last_qr_data = None
        if len(self.qr_path) < 5:
            self.add_waypoints([self._get_hold_waypoint(duration=2.5) for _ in range(2)])
            self.status = QRMissionStatus.ROOM_SCAN
            self.logger.info(f"Finished gap {self.gap_idx}. QR sequence: {self.qr_path}")
        else:
            self.waypoints = []
            self.add_waypoints([self._get_hold_waypoint(duration=2.5) for _ in range(2)])
            self.status = QRMissionStatus.FIND_LAND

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
        elif not self.room_last_waypoint or self.waypoints[wp_idx] == self.room_last_waypoint:
            # Continue searching - perform room scan with interpolation
            self.logger.info("Searching for landing QR - scanning room")
            room_scan = self.drone.lidar.get_room_data(
                scan_height=self.FLIGHT_Z,
                hold_time_seconds=1.5,  # Hold 2 seconds at each point
                distance_from_wall=0.8,
                b_step=0.8
            )
            if room_scan is not None:
                distances, angles, scaned_gaps, _, path, waypoints = room_scan
                # Apply interpolation with 2 intermediate points
                interpolated_waypoints = self.interpolate_waypoints(waypoints, interpolation_count=2)
                Thread(
                    target=self.drone.lidar.visualize_once,
                    args=(distances, angles, scaned_gaps, path, interpolated_waypoints)
                ).start()
                 
                global_waypoints = self.drone.convert_waypoints_to_global(waypoints=interpolated_waypoints)
                # Filter out waypoints we've already visited
                new_waypoints = []
                for waypoint in global_waypoints:
                    is_new = True
                    for existing_waypoint in self.room_waypoints:
                        if waypoint.in_range(other=existing_waypoint, radius=1.75):
                            is_new = False
                            break
                    if is_new:
                        new_waypoints.append(waypoint)
                if new_waypoints:
                    self.room_last_waypoint = new_waypoints[-1]
                    self.add_waypoints(new_waypoints)
                    self.logger.info(f"Added {len(new_waypoints)} search waypoints")
    
    def _process_on_align_to_land(self, wp_idx: int):
        """Process alignment with landing QR"""
        # Check if we need further alignment
        # qr_data, local_offset = self.drone.camera_down.get_qr_with_offset()
        
        # Generate target code
        # target_landing_code = ''.join(str(qr) for qr in self.qr_path)
        
        # if qr_data == target_landing_code:
        #     if self.drone.camera_down.is_qr_centered(threshold_percent=15.0):
        self.logger.info("QR centered - landing")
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
            # elif local_offset:
            #     # Need more alignment - convert to global
            #     position = self.drone.loc_pos_sensor.get_position()
                
            #     global_offset_x, global_offset_y = self.local_to_global_offset(
            #         local_offset[0], local_offset[1]
            #     )
                
            #     # Smaller coefficient for fine adjustment
            #     soft_coef = 0.7
            #     global_offset_x *= soft_coef
            #     global_offset_y *= soft_coef
                
            #     align_waypoint = WayPoint(
            #         x=position.x + global_offset_x,
            #         y=position.y + global_offset_y,
            #         z=self.FLIGHT_Z,
            #         relative_yaw_deg=0.0,
            #         hold_time_seconds=1.0
            #     )
                
            #     self.waypoints = []
            #     self.add_waypoint(align_waypoint)
            #     self.logger.info(f"Refining alignment: local=({local_offset[0]:.2f}, {local_offset[1]:.2f}), global=({global_offset_x:.2f}, {global_offset_y:.2f})")
        # else:
        #     # Lost QR - go back to searching
        #     self.logger.warning("Lost landing QR - resuming search")
        #     self.landing_qr_found = False
        #     self.status = QRMissionStatus.FIND_LAND
    
    def _process_on_landing(self, wp_idx: int):
        """Process landing"""
        self.logger.info("Landing sequence complete - calling land service")
        self.drone.land_client.land()
        # Mission will be completed by mission controller

    def on_mission_complete(self):
        """Called when mission completes"""
        self.logger.info('QR Mission completed')
        if self.bottom_cam_enhanced:
            self.drone.camera_down.enhance_search = False
            self.drone.camera_down.multidetect = False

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
        return WayPoint(x=position.x, y=position.y, z=0, relative_yaw_deg=0, hold_time_seconds=1)
    
    def _add_gap_waypoint(self, gap_index: int):
        """Add waypoints to approach gap using intersection points"""
        if gap_index >= len(self.room_gaps):
            self.logger.error(f"Gap index {gap_index} out of range")
            return
        gap = self.room_gaps[gap_index]
        self.logger.info(f"Approaching gap {gap_index}: center ({gap.center[0]:.2f}, {gap.center[1]:.2f})")
        point1, point2 = gap.find_approach_points(self.gap_approach_distance)
        current_pos = self.drone.loc_pos_sensor.get_position()
        dist1 = math.sqrt((point1[0] - current_pos.x)**2 + (point1[1] - current_pos.y)**2)
        dist2 = math.sqrt((point2[0] - current_pos.x)**2 + (point2[1] - current_pos.y)**2)
        if dist1 <= dist2:
            target_point = point1
            farther_point = point2
        else:
            target_point = point2
            farther_point = point1
        doorway_angle = math.atan2(farther_point[1] - target_point[1], 
                                   farther_point[0] - target_point[0])
        doorway_angle = (math.degrees(doorway_angle) + 360) % 360
        drone_angle = self.drone.imu_sensor.get_yaw_ENU()
        approach_waypoint = WayPoint(
            x=target_point[0],
            y=target_point[1],
            z=self.FLIGHT_Z,
            relative_yaw_deg=drone_angle - doorway_angle,
            hold_time_seconds=4.0
        )
        self.add_waypoint(approach_waypoint)
        self.current_gap_approach_points = (approach_waypoint, WayPoint(
            x=farther_point[0],
            y=farther_point[1],
            z=self.FLIGHT_Z,
            relative_yaw_deg=0.0,
            hold_time_seconds=4.0
        ))
        self.logger.info(f"Gap {gap_index}: Flying to ({target_point[0]:.2f}, {target_point[1]:.2f})")

    def _local_to_global_at_scan(self, local_x: float, local_y: float) -> tuple[float, float]:
        """Convert local coordinates from scan position to global coordinates"""
        yaw_rad = math.radians(self.scan_yaw_enu)
        cos_yaw = math.cos(yaw_rad)
        sin_yaw = math.sin(yaw_rad)
        global_x = self.scan_position.x + local_x * cos_yaw - local_y * sin_yaw
        global_y = self.scan_position.y + local_x * sin_yaw + local_y * cos_yaw
        return global_x, global_y

    def _create_safe_path_to_last(self, waypoints: list[WayPoint], hold_time: float = 1) -> list[WayPoint]:
        """Create safe path by averaging waypoint pairs"""
        if not waypoints:
            return []
        safe_path = []
        for i in range(0, len(waypoints) - 1, 2):
            if i + 1 < len(waypoints):
                wp1 = waypoints[i]
                wp2 = waypoints[i + 1]
                mid_x = (wp1.x + wp2.x) / 2
                mid_y = (wp1.y + wp2.y) / 2
                mid_z = (wp1.z + wp2.z) / 2
                
                mid_wp = WayPoint(
                    x=mid_x, y=mid_y, z=mid_z,
                    relative_yaw_deg=0.0,
                    hold_time_seconds=hold_time
                )
                safe_path.append(mid_wp)
        return safe_path
    
    def interpolate_waypoints(self, waypoints: list[WayPoint], interpolation_count: int = 2) -> list[WayPoint]:
        """Add intermediate waypoints between even pairs with 2 second hold time"""
        if len(waypoints) < 2:
            return waypoints
        interpolated = []
        for i in range(0, len(waypoints) - 1, 2):
            # Add first point with 2 second hold
            wp1 = waypoints[i]
            wp1.hold_time_seconds = 2.0
            interpolated.append(wp1)
            if i + 1 < len(waypoints):
                wp2 = waypoints[i + 1]
                wp2.hold_time_seconds = 2.0
                # Add intermediate points
                for j in range(1, interpolation_count + 1):
                    t = j / (interpolation_count + 1)
                    inter_x = wp1.x + (wp2.x - wp1.x) * t
                    inter_y = wp1.y + (wp2.y - wp1.y) * t
                    inter_z = wp1.z + (wp2.z - wp1.z) * t
                    inter_wp = WayPoint(
                        x=inter_x,
                        y=inter_y,
                        z=inter_z,
                        relative_yaw_deg=0.0,
                        hold_time_seconds=2.0  # 2 seconds at each point
                    )
                    interpolated.append(inter_wp)
                # Add second point
                interpolated.append(wp2)
        # Add any remaining odd waypoint
        if len(waypoints) % 2 == 1:
            last_wp = waypoints[-1]
            last_wp.hold_time_seconds = 2.0
            interpolated.append(last_wp)
        
        return interpolated
    
    def local_to_global_offset(self, local_forward: float, local_right: float) -> tuple[float, float]:
        """Convert local drone offset to global coordinates
        
        Args:
            local_forward: offset forward (positive) / backward (negative) relative to drone
            local_right: offset right (positive) / left (negative) relative to drone
        
        Returns:
            (global_x, global_y): offset in global coordinates
        """
        # Get current drone yaw in ENU (East-North-Up) frame
        yaw_enu = self.drone.imu_sensor.get_yaw_ENU()
        yaw_rad = math.radians(yaw_enu)
        
        # Rotation matrix to convert from drone local to global
        cos_yaw = math.cos(yaw_rad)
        sin_yaw = math.sin(yaw_rad)
        
        # Transform local to global
        # In ENU: X is East, Y is North
        # Drone forward aligns with yaw direction
        global_x = local_forward * cos_yaw - local_right * sin_yaw
        global_y = local_forward * sin_yaw + local_right * cos_yaw
        
        return global_x, global_y
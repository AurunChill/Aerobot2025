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
    LAND = 6


class QRMission(Mission):
    """QR code mission for room exploration"""
    FLIGHT_Z = 2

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
        self.current_gap_approach_points = None  # (point1, point2) 
        self.gap_approach_distance = 2 # Distance to approach gap
        self.gaps_before_rescan = 0 
        # QR detection control
        self.qr_bottom_value = None
        self.qr_path = []
        self.qr_detection_start_time = None
        self.gap_check_start_time = None     # When started checking gap
        self.gap_check_duration = 3.0        # How long to check for QR
        self.qr_check_interval = 0.2         # Check QR every 200ms
        self.last_qr_check_time = None       # Last time we checked QR
        self.gap_qr_detections = []          # List of QR detections at current gap

    def on_mission_start(self):
        """Initialize mission with takeoff waypoints"""
        self.add_waypoints(waypoints=[self.takeoff_point, self.takeoff_point])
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
            case _:
                self.logger.error(f"Unknown status: {self.status}")
        # self.logger.info(f"Status: {self.status.name}")

    def _process_on_room_scan(self, wp_idx: int):
        """Scan room, detect gaps, and start floor search pattern"""
        # Store current position and orientation for coordinate conversion
        self.scan_position = self.drone.loc_pos_sensor.get_position()
        self.scan_yaw_enu = self.drone.imu_sensor.get_yaw_ENU()
        # Get room scan data (returns local coordinates)
        room_scan = self.drone.lidar.get_room_data(
            scan_height=self.FLIGHT_Z,
            hold_time_seconds=1, 
            distance_from_wall=1.55
        )
        if room_scan:
            distances, angles, scaned_gaps, _, path, waypoints = room_scan
            Thread( # Start visualization in separate thread
                target=self.drone.lidar.visualize_once, 
                args=(distances, angles, scaned_gaps, path, waypoints)
            ).start()
            # Convert to global
            gaps: list[Gap] = []
            for gap in scaned_gaps:
                # Convert to global
                global_x1, global_y1 = self._local_to_global_at_scan(gap.x1, gap.y1)
                global_x2, global_y2 = self._local_to_global_at_scan(gap.x2, gap.y2)
                gaps.append(Gap(
                    x1=global_x1, y1=global_y1,
                    x2=global_x2, y2=global_y2,
                    start_idx=gap.start_idx, end_idx=gap.end_idx
                ))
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
            self.status = QRMissionStatus.LAND

    def _process_on_qr_floor_search(self, wp_idx: int):
        """Search for QR code on floor during zigzag pattern"""
        # Check if we've completed the search pattern
        if wp_idx == self.get_waypoint_count() - 1:
            self.logger.warning('All path points completed. Scanning again')
            relative_yaw = -((self.drone.imu_sensor.get_yaw_NED() + 180) % 360) - 180
            self.add_waypoint(self._get_hold_waypoint(duration=3, relative_yaw_deg=relative_yaw))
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
                # Time's up - check if we found any QR codes
                self.gap_check_start_time = None
                if self.gap_qr_detections:
                    qr_value = self.gap_qr_detections[-1]
                    if qr_value == self.qr_bottom_value:
                        # QR matches - fly through gap
                        self.waypoints = self.waypoints[:wp_idx - 1]
                        self.add_waypoint(self.current_gap_approach_points[1])
                        self.add_waypoint(self.current_gap_approach_points[1])
                        self.status = QRMissionStatus.MOVE_THROUGH_GAP
                        self.logger.info(f'Gap QR detected: {qr_value}. Moving through gap.')
                        return  # Exit early - we're done with this gap
                # Either no QR found OR QR didn't match - move to next gap
                self.gap_idx += 1
                if self.gap_idx >= len(self.room_gaps):
                    # All gaps checked - move to rescan position
                    self.logger.warning("All gaps checked. Moving to rescan position.")
                    if self.safe_path_to_last:
                        # Add all waypoints from safe path
                        scan_ned = (90 - self.scan_yaw_enu) % 360
                        relative_yaw = -((self.drone.imu_sensor.get_yaw_NED() - scan_ned + 180) % 360) - 180
                        self.safe_path_to_last.insert(0, (self._get_hold_waypoint(
                            duration=3, relative_yaw_deg=relative_yaw
                        )))
                        for wp in self.safe_path_to_last:
                            self.add_waypoint(wp)
                        self.status = QRMissionStatus.RESCAN_MOVING
                        self.logger.info(f"Added {len(self.safe_path_to_last)} waypoints for safe movement to rescan position")
                else:
                    self._add_gap_waypoint(self.gap_idx)

    def _process_on_move_through_gap(self):
        """Process movement through gap"""
        self.add_waypoints([self._get_hold_waypoint(duration=1.5) for _ in range(2)])
        self.room_gaps = []
        self.gaps_before_rescan = 0
        self.room_last_waypoint = None
        self.room_waypoints = []
        self.safe_path_to_last = []
        self.qr_bottom_value = None
        self.drone.camera_down.last_qr_data = None
        self.drone.camera.last_qr_data = None
        self.status = QRMissionStatus.ROOM_SCAN
        self.logger.info(f"Finished gap {self.gap_idx}. QR sequence: {self.qr_path}")

    def _process_on_rescan_moving(self, wp_idx: int):
        """Process movement to rescan position"""
        if wp_idx == self.get_waypoint_count() - 1:
            self.logger.info("Reached rescan position, starting new scan")
            # Add a hold waypoint before scanning
            self.add_waypoint(self._get_hold_waypoint(duration=2.0))
            self.status = QRMissionStatus.ROOM_SCAN
        # Otherwise just continue moving through waypoints

    def on_mission_complete(self):
        """Called when mission completes"""
        self.logger.info('QR Mission completed')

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
        return WayPoint(x=position.x, y=position.y, z=0, relative_yaw_deg=0, hold_time_seconds=0)
    
    def _add_gap_waypoint(self, gap_index: int):
        """Add waypoints to approach gap using intersection points"""
        if gap_index >= len(self.room_gaps):
            self.logger.error(f"Gap index {gap_index} out of range. Error in gap index")
            return
        gap = self.room_gaps[gap_index]
        self.logger.error(f"I AM GOING TO GAP {gap_index}: {gap.center[0]}, {gap.center[1]}")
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

        doorway_angle = math.atan2(farther_point[1] - target_point[1], farther_point[0] - target_point[0])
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
        self.logger.error(f"Gap {gap_index}: Flying to approach point ({target_point[0]:.2f}, {target_point[1]:.2f})")

    def _local_to_global_at_scan(self, local_x: float, local_y: float) -> tuple[float, float]:
        """Convert local coordinates from scan position to global coordinates"""
        # Use the scan position and orientation
        yaw_rad = math.radians(self.scan_yaw_enu)
        cos_yaw = math.cos(yaw_rad)
        sin_yaw = math.sin(yaw_rad)
        
        # Convert local to global using scan position
        global_x = self.scan_position.x + local_x * cos_yaw - local_y * sin_yaw
        global_y = self.scan_position.y + local_x * sin_yaw + local_y * cos_yaw
        
        return global_x, global_y


    def _create_safe_path_to_last(self, waypoints: list[WayPoint], hold_time: float = 1) -> list[WayPoint]:
        """Create safe path by averaging waypoint pairs and adding final point with north orientation"""
        if not waypoints:
            return []
        safe_path = []
        # Process waypoints in pairs
        for i in range(0, len(waypoints) - 1, 2):  # Step by 2
            if i + 1 < len(waypoints):
                # Get pair of waypoints
                wp1 = waypoints[i]
                wp2 = waypoints[i + 1]
                # Calculate midpoint
                mid_x = (wp1.x + wp2.x) / 2
                mid_y = (wp1.y + wp2.y) / 2
                mid_z = (wp1.z + wp2.z) / 2
                # Create midpoint waypoint
                mid_wp = WayPoint(
                    x=mid_x, y=mid_y, z=mid_z,
                    relative_yaw_deg=0.0,
                    hold_time_seconds=hold_time
                )
                safe_path.append(mid_wp)
        return safe_path
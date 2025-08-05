import math
import time
from enum import Enum
from threading import Thread

from aerobot_qr_search.missions.missions import Mission
from aerobot_qr_search.drone import Drone
from aerobot_qr_search.waypoints import WayPoint
from aerobot_qr_search.mavros_lidar import Gap


class QRMissionStatus(Enum):
    STARTING = 0
    ROOM_SCAN = 3
    MOVE_TO_GAP = 4
    QR_FLOOR_SEARCH = 6
    LAND = 7


class QRMission(Mission):
    """
    QR code mission for room exploration
    """
    FLIGHT_Z = 1.75

    def __init__(self, drone: Drone):
        super().__init__(name="QR Code Mission", drone=drone)
        self.initial_yaw = None
        self.status: QRMissionStatus = QRMissionStatus.STARTING
        self.takeoff_point = WayPoint(x=0.0, y=0.0, z=self.FLIGHT_Z, relative_yaw_deg=0.0, hold_time_seconds=3.0)
        self.qr_bottom_value = None
        self.qr_path = []
        self.room_gaps: list[Gap] = []
        self.gap_idx = None
        
        # Store scan position and orientation for converting local gaps to global
        self.scan_position = None
        self.scan_yaw_enu = None
        
        # Store global gap positions
        self.global_gap_positions = []
        
        # QR detection control
        self.qr_detection_start_time = None
        self.qr_detection_timeout = 5.0  # seconds to wait for QR detection at gap
        
        # Mission control
        self.room_scan_count = 0
        self.max_room_scans = 3  # Maximum number of room scans before landing

    def on_mission_start(self):
        """Initialize mission with takeoff waypoints"""
        self.add_waypoints(waypoints=[self.takeoff_point, self.takeoff_point])
        
    def on_setpoint_callback(self):
        """Called at 20Hz during mission execution"""
        pass
    
    def on_waypoint_reached(self, waypoint_index):
        """Process waypoint reached event based on current status"""
        match self.status:
            case QRMissionStatus.STARTING:
                self._process_on_starting()
            case QRMissionStatus.ROOM_SCAN:
                self._process_on_room_scan()
            case QRMissionStatus.MOVE_TO_GAP:
                self._process_on_move_to_gap(wp_idx=waypoint_index)
            case QRMissionStatus.QR_FLOOR_SEARCH:
                self._process_on_qr_floor_search(wp_idx=waypoint_index)
        self.logger.info(f"Status: {self.status.name}")

    def _clear_qr_data(self):
        """Clear QR data from both cameras"""
        self.drone.camera.clear_qr_data()
        self.drone.camera_down.clear_qr_data()
        self.logger.info("Cleared QR data from cameras")

    def _process_on_starting(self):
        """Process startup - record initial yaw and transition to room scan"""
        self.initial_yaw = self.drone.imu_sensor.get_yaw_NED()
        self.logger.info(f"Initial yaw recorded: {self.initial_yaw:.1f}° (NED system)")
        self.status = QRMissionStatus.ROOM_SCAN
        self.add_waypoint(self.takeoff_point)

    def _process_on_room_scan(self):
        """Scan room, detect gaps, and start floor search pattern"""
        self.room_scan_count += 1
        
        # Check if we've done too many room scans
        if self.room_scan_count > self.max_room_scans:
            self.logger.warning(f"Maximum room scans ({self.max_room_scans}) reached. Landing.")
            self.add_waypoint(self._get_land_waypoint())
            self.status = QRMissionStatus.LAND
            return
        
        # Store current position and orientation for coordinate conversion
        self.scan_position = self.drone.loc_pos_sensor.get_position()
        self.scan_yaw_enu = self.drone.imu_sensor.get_yaw_ENU()
        
        # Get room scan data (returns local coordinates)
        room_scan = self.drone.lidar.get_room_data(
            initial_yaw=self.initial_yaw, 
            scan_height=self.FLIGHT_Z,
            hold_time_seconds=1, 
            distance_from_wall=1
        )
        
        if room_scan:
            distances, angles, gaps, _, path, waypoints = room_scan
            
            # Visualize room scan
            thread = Thread(target=self.drone.lidar.visualize_once, 
                          args=(distances, angles, gaps, path, waypoints))
            thread.start()
            
            self.logger.info(f'Room Scan #{self.room_scan_count} Finished. Gaps found: {len(gaps)}')
            
            # Store gaps and convert their positions to global coordinates
            self.room_gaps = gaps
            self.global_gap_positions = []
            
            # Convert each gap's local position to global coordinates
            for gap in gaps:
                local_x, local_y = gap.center
                # Convert using ENU frame (x=east, y=north)
                global_x, global_y = self._local_to_global_at_scan(local_x, local_y)
                self.global_gap_positions.append((global_x, global_y))
                self.logger.info(f"Gap: local({local_x:.2f}, {local_y:.2f}) -> global({global_x:.2f}, {global_y:.2f})")
            
            # Convert waypoints to global and add them
            global_waypoints = self.drone.convert_waypoints_to_global(waypoints=waypoints)
            self.add_waypoints(global_waypoints)
            self.status = QRMissionStatus.QR_FLOOR_SEARCH
        else:
            self.logger.warning("Room scan failed. Landing.")
            self.add_waypoint(self._get_land_waypoint())
            self.status = QRMissionStatus.LAND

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

    def _process_on_qr_floor_search(self, wp_idx: int):
        """Search for QR code on floor during zigzag pattern"""
        # Check if we've completed the search pattern
        if wp_idx == self.get_waypoint_count() - 1:
            # Floor search completed without finding QR code
            if not self.qr_bottom_value:
                self.logger.warning("Floor search completed without finding QR code. Landing.")
                self.add_waypoint(self._get_land_waypoint())
                self.status = QRMissionStatus.LAND
                return
            else:
                # This shouldn't happen if QR was found earlier
                self.logger.warning("Reached end of floor search with QR value. This is unexpected.")
                self.status = QRMissionStatus.ROOM_SCAN
                return
            
        # Check for QR code detection on bottom camera
        if self.drone.camera_down.last_qr_data is not None:
            qr_value = self.drone.camera_down.last_qr_data[0]
            if qr_value != '' and self.qr_bottom_value != qr_value:
                self.qr_bottom_value = qr_value
                self.qr_path.append(qr_value)
                
                # Clear remaining waypoints
                self.waypoints = self.waypoints[:wp_idx + 1]
                
                # Clear QR data and start checking gaps
                self._clear_qr_data()
                self.gap_idx = 0
                self._add_gap_waypoints(self.gap_idx)
                self.status = QRMissionStatus.MOVE_TO_GAP
                self.logger.info(f'Floor QR detected: {qr_value}. Moving to gaps.')

    def _add_gap_waypoints(self, gap_index: int):
        """Add waypoints to approach gap - first turn, then move, then wait"""
        if gap_index >= len(self.global_gap_positions):
            self.logger.error(f"Gap index {gap_index} out of range")
            return
            
        # Get global position of gap
        gap_global_x, gap_global_y = self.global_gap_positions[gap_index]
        
        # Current drone position
        current_pos = self.drone.loc_pos_sensor.get_position()
        
        # Vector from drone to gap
        dx = gap_global_x - current_pos.x
        dy = gap_global_y - current_pos.y
        distance = math.sqrt(dx*dx + dy*dy)
        
        # Calculate target yaw to face the gap
        target_yaw_enu = math.degrees(math.atan2(dy, dx))
        current_yaw_enu = self.drone.imu_sensor.get_yaw_ENU()
        relative_yaw = target_yaw_enu - current_yaw_enu
        
        # Normalize to [-180, 180]
        while relative_yaw > 180:
            relative_yaw -= 360
        while relative_yaw < -180:
            relative_yaw += 360
        
        # Step 1: Turn towards gap (stay in place)
        turn_waypoint = WayPoint(
            x=current_pos.x,
            y=current_pos.y,
            z=self.FLIGHT_Z,
            relative_yaw_deg=relative_yaw,
            hold_time_seconds=2.0  # Wait for turn to complete
        )
        self.add_waypoint(turn_waypoint)
        
        # Step 2: Move towards gap (approach distance improved)
        approach_distance = 1.8  # Closer approach to door
        if distance > approach_distance:
            approach_ratio = (distance - approach_distance) / distance
            waypoint_x = current_pos.x + dx * approach_ratio
            waypoint_y = current_pos.y + dy * approach_ratio
        else:
            # If already close, move even closer
            waypoint_x = gap_global_x - dx / distance * 0.5  # 0.5m from gap center
            waypoint_y = gap_global_y - dy / distance * 0.5
        
        move_waypoint = WayPoint(
            x=waypoint_x,
            y=waypoint_y,
            z=self.FLIGHT_Z,
            relative_yaw_deg=0.0,  # No additional turn needed
            hold_time_seconds=1.0  # Brief pause after movement
        )
        self.add_waypoint(move_waypoint)
        
        # Step 3: Wait and scan for QR code
        scan_waypoint = WayPoint(
            x=waypoint_x,
            y=waypoint_y,
            z=self.FLIGHT_Z,
            relative_yaw_deg=0.0,
            hold_time_seconds=4.0  # Extended time to scan QR
        )
        self.add_waypoint(scan_waypoint)
        
        self.logger.info(f"Gap {gap_index}: Turn {relative_yaw:.1f}°, move to ({waypoint_x:.2f}, {waypoint_y:.2f}), then scan")

    def _process_on_move_to_gap(self, wp_idx: int):
        """Check gap QR codes and navigate through matching gap"""
        # Get current waypoint
        current_wp = self.waypoints[wp_idx] if wp_idx < len(self.waypoints) else None
        if current_wp is None:
            return
            
        # Skip turn and move waypoints - only check QR during scan waypoint
        if current_wp.hold_time_seconds < 3.0:  # Scan waypoint has 4.0s hold time
            return
        
        # Start QR detection timing if not started
        if self.qr_detection_start_time is None:
            self.qr_detection_start_time = time.time()
            self.logger.info(f"Starting QR detection at gap {self.gap_idx}")
        
        # Check front camera for QR code (only if data is fresh)
        qr_detected = False
        front_value = None
        
        if self.drone.camera.is_qr_data_fresh():
            fresh_qr_data = self.drone.camera.get_fresh_qr_data()
            if fresh_qr_data is not None:
                front_value = fresh_qr_data[0]
                if front_value != '':
                    qr_detected = True
                    self.logger.info(f'Gap QR detected: {front_value} (looking for {self.qr_bottom_value})')
        
        # Check if we've been trying to detect QR for too long
        detection_time = time.time() - self.qr_detection_start_time
        
        if qr_detected and front_value == self.qr_bottom_value:
            # Found matching gap - navigate through it
            self.logger.info('QR codes match! Navigating through gap.')
            self.waypoints = self.waypoints[:wp_idx + 1]
            
            # Sequence: lower altitude, move forward, raise altitude, wait
            self.add_waypoint(self._create_altitude_waypoint(self.FLIGHT_Z - 0.5, hold_time_seconds=2.0))
            self.add_waypoint(self._create_forward_waypoint(distance=12.0, hold_time_seconds=2.0))
            self.add_waypoint(self._create_altitude_waypoint(self.FLIGHT_Z, hold_time_seconds=3.0))
            self.status = QRMissionStatus.ROOM_SCAN
            self.qr_detection_start_time = None
            
        elif qr_detected and front_value != self.qr_bottom_value:
            # QR doesn't match - try next gap immediately
            self.logger.info(f'QR mismatch: found {front_value}, need {self.qr_bottom_value}. Trying next gap.')
            self._try_next_gap(wp_idx)
            
        elif detection_time > self.qr_detection_timeout:
            # Timeout - try next gap
            self.logger.info(f'QR detection timeout ({self.qr_detection_timeout}s). Trying next gap.')
            self._try_next_gap(wp_idx)

    def _try_next_gap(self, wp_idx: int):
        """Try the next gap or land if no more gaps"""
        self.gap_idx += 1
        self.qr_detection_start_time = None
        
        if self.gap_idx >= len(self.room_gaps):
            # No matching gap found - land
            self.logger.warning('No matching gap found. Landing.')
            self.waypoints = self.waypoints[:wp_idx + 1]
            self.add_waypoint(self._get_land_waypoint())
            self.status = QRMissionStatus.LAND
        else:
            # Move to next gap
            self.logger.info(f'Trying next gap (index {self.gap_idx})')
            self.waypoints = self.waypoints[:wp_idx + 1]
            self._clear_qr_data()  # Clear old QR data
            self._add_gap_waypoints(self.gap_idx)

    def on_mission_complete(self):
        """Called when mission completes"""
        self.logger.info('QR Mission completed')

    def _get_land_waypoint(self) -> WayPoint:
        """Create landing waypoint at current position"""
        position = self.drone.loc_pos_sensor.get_position()
        return WayPoint(x=position.x, y=position.y, z=0, relative_yaw_deg=0, hold_time_seconds=0)
    
    def _create_altitude_waypoint(self, altitude: float, hold_time_seconds: float = 1.0):
        """Create waypoint at specified altitude maintaining current position"""
        position = self.drone.loc_pos_sensor.get_position()
        return WayPoint(
            x=position.x, 
            y=position.y, 
            z=altitude, 
            relative_yaw_deg=0, 
            hold_time_seconds=hold_time_seconds
        )
    
    def _create_forward_waypoint(self, distance: float, hold_time_seconds: float = 0.0) -> WayPoint:
        """
        Create waypoint directly forward from current position
        Uses NED frame: x=forward (north direction), y=right (east direction)
        Current drone yaw determines the actual global direction
        """
        position = self.drone.loc_pos_sensor.get_position()
        
        # Move forward in NED frame (x=forward relative to drone)
        local_dx, local_dy = distance, 0.0
        global_x, global_y = self.drone.local_to_global(local_dx, local_dy, frame="NED")
        
        return WayPoint(
            x=global_x,
            y=global_y,
            z=position.z,
            relative_yaw_deg=0.0,
            hold_time_seconds=hold_time_seconds
        )
# mission_controller.py
import time
import threading
import math

from aerobot_qr_search.drone import Drone
from aerobot_qr_search.missions.missions import Mission


class MissionStatus:
    """Mission status constants"""
    INACTIVE = "inactive"
    STARTING = "starting"
    ACTIVE = "active"
    COMPLETED = "completed"
    FAILED = "failed"
    EMERGENCY_STOP = "emergency_stop"


class MissionController:
    """
    Generic mission controller that works with any Mission implementation
    Handles common OFFBOARD logic while delegating mission-specific behavior to Mission objects
    """
    
    def __init__(self, drone: Drone):
        """Initialize MissionController using existing Drone object"""
        self.drone = drone
        self.node = drone.node
        self.logger = drone.logger
        self.current_mission: Mission = None
        
        # Mission state
        self.status = MissionStatus.INACTIVE
        self.cur_waypoint_counter = 0
        self.mission_start_time = None
        self.mission_thread = None
        self.waypoint_reached_time = None

        self.initial_yaw = None
        self.waypoint_start_yaw = None 
        
        # Tolerances for waypoint completion
        self.position_tolerance = 0.8  # meters
        self.yaw_tolerance = 15.0      # degrees
        
        # Create timer for OFFBOARD setpoint publishing (20Hz = 50ms) 
        self.setpoint_timer = self.node.create_timer(0.05, self._setpoint_callback)
        self.logger.info("Generic MissionController initialized")

    def start_mission(self, mission: Mission, use_cams: bool = True):
        """Start specified mission object"""
        if self.status == MissionStatus.ACTIVE:
            self.logger.warning("Mission already active!")
            return False
        
        self.logger.info(f"Starting mission: {mission.name}")
        self.current_mission = mission
        mission.logger = self.logger  # Give mission access to logger
        self.status = MissionStatus.STARTING
        self.cur_waypoint_counter = 0

        # Get initial yaw in NED system (from IMU)
        self.initial_yaw = self.drone.imu_sensor.get_yaw_NED()
        self.logger.info(f"Initial yaw recorded: {self.initial_yaw:.1f}° (NED system)")
        
        # Mission-specific startup
        if use_cams:
            self.start_cams()
        mission.on_mission_start()
        
        # Start mission sequence
        self.mission_thread = threading.Thread(target=self._execute_mission_sequence, daemon=True)
        self.mission_thread.start()
        
        return True
    
    def start_cams(self):
        """Start camera visualization"""
        self.drone.camera.start_camera_visualization(window_name='Camera Feed', size=(640, 480))
        self.drone.camera_down.start_camera_visualization(window_name='Camera Down Feed', size=(640, 480))

    def stop_cams(self):
        """Stop camera visualization"""
        if self.drone.camera.visualizing:
            self.drone.camera.stop_camera_visualization()
        if self.drone.camera_down.visualizing:
            self.drone.camera_down.stop_camera_visualization()
    
    def stop_mission(self):
        """Stop current mission and hover"""
        self.logger.info("Stopping mission...")
        self.status = MissionStatus.INACTIVE
        self.drone.velocity_sp.hover()
        if self.current_mission:
            self.current_mission.on_mission_complete()
        self.stop_cams()
    
    def emergency_stop(self):
        """Emergency stop - immediate hover"""
        self.logger.warning("EMERGENCY STOP!")
        self.status = MissionStatus.EMERGENCY_STOP
        self.drone.velocity_sp.emergency_stop()
        if self.current_mission:
            self.current_mission.on_mission_complete()
        self.stop_cams()
    
    def _ned_to_enu_yaw(self, yaw_ned_deg: float) -> float:
        """
        Convert yaw from NED to ENU coordinate system
        NED: 0° = North, 90° = East
        ENU: 0° = East, 90° = North
        Conversion: ENU = (90 - NED) % 360
        """
        return (90.0 - yaw_ned_deg) % 360.0
    
    def _setpoint_callback(self):
        """Called at 20Hz - publishes setpoints and checks waypoint completion"""
        # Mission-specific callback logic
        if self.current_mission and self.status == MissionStatus.ACTIVE:
            self.current_mission.on_setpoint_callback()

        if self.status == MissionStatus.ACTIVE:
            self._execute_current_waypoint()
        elif self.status == MissionStatus.STARTING:
            # During startup, hover at takeoff position with initial yaw
            if self.initial_yaw is not None:
                # Convert initial yaw from NED to ENU for publish_setpoint
                initial_yaw_enu = self._ned_to_enu_yaw(self.initial_yaw)
                initial_yaw_rad = math.radians(initial_yaw_enu)
                self.drone.position_sp.publish_setpoint(0.0, 0.0, 2.0, initial_yaw_rad)
            else:
                self.drone.position_sp.publish_setpoint(0.0, 0.0, 2.0, 0.0)
        else:
            # Default: hover to prevent failsafe
            self.drone.position_sp.publish_setpoint(0.0, 0.0, 2.0, 0.0)
    
    def _execute_mission_sequence(self):
        """Execute complete OFFBOARD mission using sensor feedback"""
        try:
            # Initialize mission
            self.logger.info("Starting setpoint stream...")
            self.mission_start_time = time.time()
            self.waypoint_reached_time = None
            time.sleep(2)
            
            # Set OFFBOARD mode
            self.logger.info("Setting OFFBOARD mode...")
            success = self.drone.set_mode_client.set_offboard_mode()
            if not success:
                self.status = MissionStatus.FAILED
                return
            time.sleep(1)
            
            # Arm drone
            self.logger.info("Arming drone...")
            success = self.drone.arming_client.arm()
            if not success:
                self.status = MissionStatus.FAILED
                return
            
            # Mission active
            self.status = MissionStatus.ACTIVE
            self.logger.info("Mission started - using sensor feedback!")
            
            # Wait for mission completion
            while (self.status == MissionStatus.ACTIVE):
                time.sleep(1)
            
            # Mission completed
            self.status = MissionStatus.COMPLETED
            self.logger.info("Mission completed successfully!")
            
            # Mission-specific completion
            if self.current_mission:
                self.current_mission.on_mission_complete()
            
            # Disarm
            self.drone.land_client.land()
            time.sleep(5)
            self.drone.arming_client.disarm()
            self.logger.info("Drone disarmed")
            self.logger.info("Total mission time: {:.2f}s".format(time.time() - self.mission_start_time))
            
        except Exception as e:
            self.logger.error(f"Mission failed: {e}")
            self.status = MissionStatus.FAILED
            self.emergency_stop()
    
    def _execute_current_waypoint(self):
        """Execute current waypoint and check completion using sensor data"""
        if not self.current_mission:
            return
        waypoints = self.current_mission.waypoints
        if not waypoints:
            self.logger.debug("Waypoints list is empty, waiting for mission to add waypoints...")
            return
        if self.cur_waypoint_counter >= len(waypoints) and len(waypoints) > 0:
            self.cur_waypoint_counter = len(waypoints) - 1
            self.waypoint_start_yaw = None
            self.waypoint_reached_time = None
            self.logger.info(f"Waypoints trimmed, adjusted counter to {self.cur_waypoint_counter}")
        if not waypoints or self.cur_waypoint_counter >= len(waypoints):
            self.logger.debug("No valid waypoint to execute — waiting for mission to add more")
            return
        if self.cur_waypoint_counter >= self.current_mission.get_waypoint_count():
            self.logger.debug("No more waypoints to execute — waiting for mission update")
            return
        wp = waypoints[self.cur_waypoint_counter]
        if self.waypoint_start_yaw is None:
            self.waypoint_start_yaw = self.drone.imu_sensor.get_yaw_NED()
            self.logger.info(f"Starting waypoint {self.cur_waypoint_counter+1} from yaw: {self.waypoint_start_yaw:.1f}°")
        target_absolute_yaw_ned = (self.waypoint_start_yaw + wp.relative_yaw_deg) % 360
        target_absolute_yaw_enu = self._ned_to_enu_yaw(target_absolute_yaw_ned)
        yaw_rad = math.radians(target_absolute_yaw_enu)
        self.drone.position_sp.publish_setpoint(x=wp.x, y=wp.y, z=wp.z, yaw=yaw_rad)
        if self._is_waypoint_reached(wp.x, wp.y, wp.z, wp.relative_yaw_deg):
            if self.waypoint_reached_time is None:
                self.waypoint_reached_time = time.time()
                self.logger.info(f"✓ Waypoint {self.cur_waypoint_counter+1} REACHED! "
                                f"Target: ({wp.x:.2f}, {wp.y:.2f}, {wp.z:.2f}) "
                                f"yaw={wp.relative_yaw_deg:.1f}° "
                                f"Holding for {wp.hold_time_seconds}s...")
                self.current_mission.on_waypoint_reached(self.cur_waypoint_counter)
            if wp.hold_time_seconds <= 0 or (time.time() - self.waypoint_reached_time >= wp.hold_time_seconds):
                self.cur_waypoint_counter += 1
                self.waypoint_reached_time = None
                self.waypoint_start_yaw = None
                if self.cur_waypoint_counter < len(waypoints):
                    self.logger.info(f"Moving to waypoint {self.cur_waypoint_counter + 1}")

    
    def _is_waypoint_reached(self, target_x: float, target_y: float, 
                        target_z: float, target_yaw_relative: float) -> bool:
        """Check if waypoint is reached using REAL SENSOR DATA"""
        current_pos = self.drone.loc_pos_sensor.get_position()        
        current_yaw_ned = self.drone.imu_sensor.get_yaw_NED()
        if self.waypoint_start_yaw is not None:
            target_abs_yaw_ned = (self.waypoint_start_yaw + target_yaw_relative) % 360
        else:
            # Fallback to initial_yaw if waypoint_start_yaw not set
            target_abs_yaw_ned = (self.initial_yaw + target_yaw_relative) % 360
        # Calculate 3D distance error
        pos_error = math.sqrt((current_pos.x - target_x)**2 + 
                            (current_pos.y - target_y)**2 + 
                            (current_pos.z - target_z)**2)
        # Calculate yaw error
        yaw_error = abs(current_yaw_ned - target_abs_yaw_ned)
        if yaw_error > 180:
            yaw_error = 360 - yaw_error
        # Check tolerances
        position_ok = pos_error < self.position_tolerance
        yaw_ok = yaw_error < self.yaw_tolerance
        return position_ok and yaw_ok
    
    def print_sensor_debug(self):
        """Print detailed sensor information"""
        current_yaw_ned = self.drone.imu_sensor.get_yaw_NED()
        current_yaw_enu = self._ned_to_enu_yaw(current_yaw_ned)
        
        self.logger.info(f"Current yaw: {current_yaw_ned:.1f}° (NED), {current_yaw_enu:.1f}° (ENU)")
        self.logger.info(f"Initial yaw: {self.initial_yaw:.1f}° (NED)")
        
        self.drone.loc_pos_sensor.print_full_info()
        self.drone.barometer.print_full_info()
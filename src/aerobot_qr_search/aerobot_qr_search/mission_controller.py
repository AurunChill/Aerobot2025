#!/usr/bin/env python3

"""
Generic mission controller for drone operations.

Provides OFFBOARD mission execution framework that works with any Mission
implementation while handling common flight control logic.
"""

import math
import threading
import time
from   typing import Optional

from   aerobot_qr_search.drone import Drone
from   aerobot_qr_search.missions.missions import Mission


class MissionStatus:
    """Mission status constants for tracking execution state.
    
    Defines all possible states that a mission can be in during its lifecycle.
    """
    INACTIVE = "inactive"
    STARTING = "starting"
    ACTIVE = "active"
    COMPLETED = "completed"
    FAILED = "failed"
    EMERGENCY_STOP = "emergency_stop"


class MissionController:
    """Generic mission controller for autonomous drone operations.
    
    Handles common OFFBOARD flight logic while delegating mission-specific
    behavior to Mission objects. Provides waypoint execution, coordinate
    system conversion, and mission lifecycle management.
    
    Attributes:
        drone (Drone): Drone object providing sensor and control interfaces.
        node: ROS2 node for timer and logging operations.
        logger: Logger instance for mission status reporting.
        current_mission (Mission): Currently executing mission object.
        status (str): Current mission execution status.
        cur_waypoint_counter (int): Index of currently executing waypoint.
        mission_start_time (float): Timestamp when mission started.
        mission_thread (threading.Thread): Background thread for mission execution.
        waypoint_reached_time (float): Timestamp when current waypoint was reached.
        initial_yaw (float): Initial drone yaw orientation in NED coordinates.
        waypoint_start_yaw (float): Yaw at start of current waypoint execution.
        position_tolerance (float): Tolerance for waypoint position accuracy.
        yaw_tolerance (float): Tolerance for waypoint yaw accuracy.
        setpoint_timer: ROS2 timer for 20Hz setpoint publishing.
    """

    def __init__(self, drone: Drone):
        """Initialize MissionController with drone interface.
        
        Sets up mission execution framework including timers, tolerances,
        and coordinate system handling for autonomous flight operations.
        
        Args:
            drone (Drone): Drone object providing sensor and control interfaces.
        """
        self.drone = drone
        self.node = drone.node
        self.logger = drone.logger
        self.current_mission: Optional[Mission] = None
        
        # Mission execution state
        self.status = MissionStatus.INACTIVE
        self.cur_waypoint_counter = 0
        self.mission_start_time: Optional[float] = None
        self.mission_thread: Optional[threading.Thread] = None
        self.waypoint_reached_time: Optional[float] = None

        # Yaw tracking for relative rotations
        self.initial_yaw: Optional[float] = None
        self.waypoint_start_yaw: Optional[float] = None
        
        # Flight tolerances for waypoint completion
        self.position_tolerance = 0.2  # meters
        self.yaw_tolerance = 5.0      # degrees
        
        # High-frequency setpoint publishing for stable OFFBOARD mode
        self.setpoint_timer = self.node.create_timer(0.05, self._setpoint_callback)
        self.logger.info("Generic MissionController initialized")

    def start_mission(self, mission: Mission) -> bool:
        """Start execution of specified mission object.
        
        Initiates mission sequence including OFFBOARD mode activation,
        arming, and waypoint execution. Mission must implement Mission
        interface for proper integration.
        
        Args:
            mission (Mission): Mission object to execute.
            
        Returns:
            bool: True if mission started successfully, False if already active.
        """
        if self.status == MissionStatus.ACTIVE:
            self.logger.warning("Mission already active!")
            return False
        
        self.logger.info(f"Starting mission: {mission.name}")
        self._initialize_mission_state(mission)
        self._start_mission_execution()
        
        return True
    
    def stop_mission(self) -> None:
        """Stop current mission execution and enter hover mode.
        
        Gracefully terminates mission execution while maintaining drone
        stability through hover commands.
        """
        self.logger.info("Stopping mission...")
        self.status = MissionStatus.INACTIVE
        self.drone.velocity_sp.hover()
        
        if self.current_mission:
            self.current_mission.on_mission_complete()
    
    def emergency_stop(self) -> None:
        """Execute emergency stop procedure with immediate hover.
        
        Immediately stops all mission execution and commands drone to
        emergency stop state for safety.
        """
        self.logger.warning("EMERGENCY STOP!")
        self.status = MissionStatus.EMERGENCY_STOP
        self.drone.velocity_sp.emergency_stop()
        self.drone.set_mode_client.set_rtl_mode()
        
        if self.current_mission:
            self.current_mission.on_mission_complete()

    def _initialize_mission_state(self, mission: Mission) -> None:
        """Initialize mission execution state and parameters.
        
        Args:
            mission (Mission): Mission object to initialize for execution.
        """
        self.current_mission = mission
        mission.logger = self.logger
        self.status = MissionStatus.STARTING
        self.cur_waypoint_counter = 0

        # Record initial yaw for relative rotation calculations
        self.initial_yaw = self.drone.imu_sensor.get_yaw_NED()
        self.logger.info(f"Initial yaw recorded: {self.initial_yaw:.1f}° (NED system)")
        
        # Execute mission-specific initialization
        mission.on_mission_start()

    def _start_mission_execution(self) -> None:
        """Start background mission execution thread.
        
        Launches daemon thread for mission sequence execution including
        OFFBOARD mode setup and autonomous flight control.
        """
        self.mission_thread = threading.Thread(
            target=self._execute_mission_sequence, 
            daemon=True
        )
        self.mission_thread.start()
    
    def _ned_to_enu_yaw(self, yaw_ned_deg: float) -> float:
        """Convert yaw from NED to ENU coordinate system.
        
        Transforms yaw angle between coordinate systems used by different
        parts of the flight stack.
        
        Args:
            yaw_ned_deg (float): Yaw angle in NED coordinates (degrees).
            
        Returns:
            float: Yaw angle in ENU coordinates (degrees).
            
        Note:
            NED: 0° = North, 90° = East
            ENU: 0° = East, 90° = North
            Conversion: ENU = (90 - NED) % 360
        """
        return (90.0 - yaw_ned_deg) % 360.0
    
    def _setpoint_callback(self) -> None:
        """High-frequency setpoint publishing callback at 20Hz.
        
        Maintains OFFBOARD mode stability through continuous setpoint
        publishing while executing waypoint navigation and mission callbacks.
        """
        # Execute mission-specific high-frequency operations
        if self.current_mission and self.status == MissionStatus.ACTIVE:
            self.current_mission.on_setpoint_callback()

        # Handle different mission states
        if self.status == MissionStatus.ACTIVE:
            self._execute_current_waypoint()
        elif self.status == MissionStatus.STARTING:
            self._publish_startup_setpoint()
        else:
            self._publish_default_setpoint()

    def _publish_startup_setpoint(self) -> None:
        """Publish setpoint during mission startup phase.
        
        Maintains stable hover at takeoff position with initial yaw
        orientation while mission initializes.
        """
        if self.initial_yaw is not None:
            initial_yaw_enu = self._ned_to_enu_yaw(self.initial_yaw)
            initial_yaw_rad = math.radians(initial_yaw_enu)
            self.drone.position_sp.publish_setpoint(0.0, 0.0, 2.0, initial_yaw_rad)
        else:
            self.drone.position_sp.publish_setpoint(0.0, 0.0, 2.0, 0.0)

    def _publish_default_setpoint(self) -> None:
        """Publish default hover setpoint to prevent failsafe activation.
        
        Ensures continuous setpoint stream even when mission is not active
        to maintain flight controller stability.
        """
        self.drone.position_sp.publish_setpoint(0.0, 0.0, 2.0, 0.0)
    
    def _execute_mission_sequence(self) -> None:
        """Execute complete OFFBOARD mission sequence using sensor feedback.
        
        Handles full mission lifecycle including mode changes, arming,
        waypoint execution, and cleanup procedures.
        """
        try:
            self._initialize_offboard_sequence()
            self._activate_offboard_mode()
            self._arm_drone()
            self._run_active_mission()
            self._complete_mission_sequence()
            
        except Exception as e:
            self.logger.error(f"Mission failed: {e}")
            self.status = MissionStatus.FAILED
            self.emergency_stop()

    def _initialize_offboard_sequence(self) -> None:
        """Initialize OFFBOARD mode sequence with setpoint stream."""
        self.logger.info("Starting setpoint stream...")
        self.mission_start_time = time.time()
        self.waypoint_reached_time = None

    def _activate_offboard_mode(self) -> None:
        """Activate OFFBOARD flight mode for autonomous control.
        
        Raises:
            RuntimeError: If OFFBOARD mode activation fails.
        """
        self.logger.info("Setting OFFBOARD mode...")
        success = self.drone.set_mode_client.set_offboard_mode()
        if not success:
            self.status = MissionStatus.FAILED
            raise RuntimeError("Failed to activate OFFBOARD mode")

    def _arm_drone(self) -> None:
        """Arm drone for flight operations.
        
        Raises:
            RuntimeError: If drone arming fails.
        """
        self.logger.info("Arming drone...")
        success = self.drone.arming_client.arm()
        if not success:
            self.status = MissionStatus.FAILED
            raise RuntimeError("Failed to arm drone")

    def _run_active_mission(self) -> None:
        """Execute active mission until completion or termination."""
        self.status = MissionStatus.ACTIVE
        self.logger.info("Mission started - using sensor feedback!")
        
        while self.status == MissionStatus.ACTIVE:
            if (hasattr(self.current_mission, 'status') and 
                self.current_mission.status is None):
                self.status = MissionStatus.COMPLETED

    def _complete_mission_sequence(self) -> None:
        """Complete mission with landing and disarming procedures."""
        self.status = MissionStatus.COMPLETED
        self.logger.info("Mission completed successfully!")
        
        if self.current_mission:
            self.current_mission.on_mission_complete()
        
        self._execute_landing_sequence()
        self._log_mission_summary()

    def _execute_landing_sequence(self) -> None:
        """Execute automated landing and disarming sequence."""
        self.drone.land_client.land()
        time.sleep(5)
        self.drone.arming_client.disarm()
        self.logger.info("Drone disarmed")

    def _log_mission_summary(self) -> None:
        """Log mission execution summary with total time."""
        if self.mission_start_time:
            total_time = time.time() - self.mission_start_time
            self.logger.info(f"Total mission time: {total_time:.2f}s")
    
    def _execute_current_waypoint(self) -> None:
        """Execute current waypoint and check completion using sensor data.
        
        Handles waypoint navigation including position control, yaw orientation,
        hold time management, and completion detection using real sensor feedback.
        """
        if not self._validate_mission_state():
            return

        waypoints = self.current_mission.waypoints
        if not self._validate_waypoint_list(waypoints):
            return

        self._adjust_waypoint_counter(waypoints)
        
        if not self._has_valid_waypoint(waypoints):
            return

        waypoint = waypoints[self.cur_waypoint_counter]
        self._execute_waypoint_navigation(waypoint)
        self._check_waypoint_completion(waypoint)

    def _validate_mission_state(self) -> bool:
        """Validate mission finish flag for waypoint execution.
        
        Returns:
            bool: True if mission is not finished yet.
        """
        if not self.current_mission:
            return False
            
        if (self.current_mission.is_finished):
            self.logger.info("Mission signaled completion")
            self.status = MissionStatus.COMPLETED
            return False
            
        return True

    def _validate_waypoint_list(self, waypoints: list) -> bool:
        """Validate waypoint list availability.
        
        Args:
            waypoints (list): List of waypoints to validate.
            
        Returns:
            bool: True if waypoints are available for execution.
        """
        if not waypoints:
            self.logger.debug("Waypoints list is empty, waiting for mission to add waypoints...")
            return False
        return True

    def _adjust_waypoint_counter(self, waypoints: list) -> None:
        """Adjust waypoint counter if it exceeds available waypoints.
        
        Args:
            waypoints (list): Current waypoint list.
        """
        if self.cur_waypoint_counter >= len(waypoints) and len(waypoints) > 0:
            self.cur_waypoint_counter = len(waypoints) - 1
            self.waypoint_start_yaw = None
            self.waypoint_reached_time = None
            self.logger.info(f"Waypoints trimmed, adjusted counter to {self.cur_waypoint_counter}")

    def _has_valid_waypoint(self, waypoints: list) -> bool:
        """Check if current waypoint counter points to valid waypoint.
        
        Args:
            waypoints (list): List of available waypoints.
            
        Returns:
            bool: True if current waypoint is valid for execution.
        """
        if (not waypoints or 
            self.cur_waypoint_counter >= len(waypoints) or
            self.cur_waypoint_counter >= self.current_mission.get_waypoint_count()):
            self.logger.debug("No valid waypoint to execute — waiting for mission update")
            return False
        return True

    def _execute_waypoint_navigation(self, waypoint) -> None:
        """Execute navigation to specified waypoint with yaw control.
        
        Args:
            waypoint: Waypoint object with position and orientation targets.
        """
        # Initialize yaw tracking for relative rotations
        if self.waypoint_start_yaw is None:
            self.waypoint_start_yaw = self.drone.imu_sensor.get_yaw_NED()
            self.logger.info(f"Starting waypoint {self.cur_waypoint_counter+1} from yaw: {self.waypoint_start_yaw:.1f}°")

        # Calculate target yaw in different coordinate systems
        target_yaw_ned = (self.waypoint_start_yaw + waypoint.relative_yaw_deg) % 360
        target_yaw_enu = self._ned_to_enu_yaw(target_yaw_ned)
        target_yaw_rad = math.radians(target_yaw_enu)

        # Publish position and yaw setpoint
        self.drone.position_sp.publish_setpoint(
            x=waypoint.x, 
            y=waypoint.y, 
            z=waypoint.z, 
            yaw=target_yaw_rad
        )

    def _check_waypoint_completion(self, waypoint) -> None:
        """Check waypoint completion and handle hold time management.
        
        Args:
            waypoint: Current waypoint being executed.
        """
        if self._is_waypoint_reached(waypoint.x, waypoint.y, waypoint.z, waypoint.relative_yaw_deg):
            if self.waypoint_reached_time is None:
                self._handle_waypoint_reached(waypoint)
            
            if self._is_hold_time_complete(waypoint):
                self._advance_to_next_waypoint()

    def _handle_waypoint_reached(self, waypoint) -> None:
        """Handle waypoint reached event with logging and mission callback.
        
        Args:
            waypoint: Waypoint that was just reached.
        """
        self.waypoint_reached_time = time.time()
        self.logger.info(
            f"✓ Waypoint {self.cur_waypoint_counter+1} REACHED! "
            f"Target: ({waypoint.x:.2f}, {waypoint.y:.2f}, {waypoint.z:.2f}) "
            f"yaw={waypoint.relative_yaw_deg:.1f}° "
            f"Holding for {waypoint.hold_time_seconds}s..."
        )
        self.current_mission.on_waypoint_reached(self.cur_waypoint_counter)

    def _is_hold_time_complete(self, waypoint) -> bool:
        """Check if waypoint hold time requirement is satisfied.
        
        Args:
            waypoint: Waypoint with hold time requirement.
            
        Returns:
            bool: True if hold time is complete or not required.
        """
        if waypoint.hold_time_seconds <= 0:
            return True
            
        if self.waypoint_reached_time is None:
            return False
            
        elapsed_time = time.time() - self.waypoint_reached_time
        return elapsed_time >= waypoint.hold_time_seconds

    def _advance_to_next_waypoint(self) -> None:
        """Advance waypoint counter and reset tracking variables."""
        self.cur_waypoint_counter += 1
        self.waypoint_reached_time = None
        self.waypoint_start_yaw = None
        
        if self.cur_waypoint_counter < len(self.current_mission.waypoints):
            self.logger.info(f"Moving to waypoint {self.cur_waypoint_counter + 1}")
    
    def _is_waypoint_reached(self, target_x: float, target_y: float, 
                            target_z: float, target_yaw_relative: float) -> bool:
        """Check if waypoint is reached using real sensor data.
        
        Compares current drone position and orientation against target
        waypoint parameters within specified tolerances.
        
        Args:
            target_x (float): Target X coordinate in meters.
            target_y (float): Target Y coordinate in meters.
            target_z (float): Target Z coordinate in meters.
            target_yaw_relative (float): Target relative yaw in degrees.
            
        Returns:
            bool: True if waypoint is reached within tolerances.
        """
        current_pos = self.drone.loc_pos_sensor.get_position()
        current_yaw_ned = self.drone.imu_sensor.get_yaw_NED()
        
        # Calculate target absolute yaw
        target_abs_yaw_ned = self._calculate_target_absolute_yaw(target_yaw_relative)
        
        # Calculate position and yaw errors
        position_error = self._calculate_position_error(current_pos, target_x, target_y, target_z)
        yaw_error = self._calculate_yaw_error(current_yaw_ned, target_abs_yaw_ned)
        
        # Check if within tolerances
        position_ok = position_error < self.position_tolerance
        yaw_ok = yaw_error < self.yaw_tolerance
        
        return position_ok and yaw_ok

    def _calculate_target_absolute_yaw(self, target_yaw_relative: float) -> float:
        """Calculate target absolute yaw from relative yaw command.
        
        Args:
            target_yaw_relative (float): Relative yaw change in degrees.
            
        Returns:
            float: Target absolute yaw in NED coordinates.
        """
        if self.waypoint_start_yaw is not None:
            return (self.waypoint_start_yaw + target_yaw_relative) % 360
        else:
            # Fallback to initial_yaw if waypoint_start_yaw not set
            return (self.initial_yaw + target_yaw_relative) % 360

    def _calculate_position_error(self, current_pos, target_x: float, 
                                 target_y: float, target_z: float) -> float:
        """Calculate 3D position error between current and target positions.
        
        Args:
            current_pos: Current drone position object.
            target_x (float): Target X coordinate.
            target_y (float): Target Y coordinate.
            target_z (float): Target Z coordinate.
            
        Returns:
            float: 3D Euclidean distance error in meters.
        """
        return math.sqrt((current_pos.x - target_x)**2 + 
                        (current_pos.y - target_y)**2 + 
                        (current_pos.z - target_z)**2)

    def _calculate_yaw_error(self, current_yaw: float, target_yaw: float) -> float:
        """Calculate minimum angular error between current and target yaw.
        
        Handles wrap-around for angular differences to find shortest rotation.
        
        Args:
            current_yaw (float): Current yaw in degrees.
            target_yaw (float): Target yaw in degrees.
            
        Returns:
            float: Minimum angular error in degrees (0-180).
        """
        yaw_error = abs(current_yaw - target_yaw)
        if yaw_error > 180:
            yaw_error = 360 - yaw_error
        return yaw_error

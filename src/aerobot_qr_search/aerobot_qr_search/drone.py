#!/usr/bin/env python3

"""
Drone management class for ROS2-based aerial robotics.

Integrates sensors, services, and setpoints for drone navigation and control.
"""

import math
import time
from   typing import Optional

from   rclpy.node import Node
from   shapely.geometry import LineString, Point

from   aerobot_qr_search.mavros_sensors import (
    IMU_Sensor, Magnetometer, Barometer, GPS_Sensor,
    LocalPositionSensor
)
from   aerobot_qr_search.mavros_lidar import Lidar
from   aerobot_qr_search.mavros_cams import CameraQR, CameraQRDown, DepthCamera, DepthCloud
from   aerobot_qr_search.mavros_services import (
    ArmingClient, LandClient, TakeoffClient, SetModeClient
)
from   aerobot_qr_search.mavros_setpoints import (
    PositionSetpoint, VelocitySetpoint, AttitudeSetpoint,
    ThrustSetpoint, NavigationSetpoints, DroneLimits
)
from   aerobot_qr_search.visualizer import Visualizer


class Drone:
    """Central class for managing drone components in ROS2 environment.

    Handles initialization and integration of sensors, services, and setpoints
    for drone operations including navigation, sensing, and control.
    """

    def __init__(self, drone_name: str, node: Node, visualizer: Visualizer = None):
        """Initialize Drone instance with required components.

        Args:
            drone_name (str): Name identifier for the drone.
            node (Node): ROS2 node for topic and service interactions.
            visualizer (Visualizer, optional): Visualizer for sensor data.
                                              Defaults to None.
        """
        self.drone_name = drone_name
        self.node = node
        self.logger = node.get_logger()
        self.visualizer = visualizer
        
        # Line-based navigation state
        self.current_path: Optional[LineString] = None
        self.path_height: float = 2.0
        self.path_speed: float = 0.5  # Fraction of max speed
        self.path_start_time: Optional[float] = None
        self.path_progress: float = 0.0  # Distance along path
        self.target_yaw: Optional[float] = None  # Target yaw for rotation
        self.rotation_system: str = 'enu'  # Coordinate system for rotation
        self.rotated: bool = True  # True when rotation is complete or no rotation needed
        
        self.init_sensors()
        self.init_services()
        self.init_setpoints()

    def init_sensors(self):
        """Initialize all sensor interfaces for the drone."""
        self.imu_sensor = IMU_Sensor(drone_name=self.drone_name, node=self.node)
        self.loc_pos_sensor = LocalPositionSensor(drone_name=self.drone_name, node=self.node)
        self.magnetometer = Magnetometer(drone_name=self.drone_name, node=self.node)
        self.barometer = Barometer(drone_name=self.drone_name, node=self.node)
        self.gps_sensor = GPS_Sensor(drone_name=self.drone_name, node=self.node)
        self.lidar = Lidar(drone_name=self.drone_name, node=self.node, visualizer=self.visualizer)
        self.camera = CameraQR(drone_name=self.drone_name, node=self.node, visualizer=self.visualizer)
        self.camera_down = CameraQRDown(drone_name=self.drone_name, node=self.node, visualizer=self.visualizer)
        self.depth_camera = DepthCamera(drone_name=self.drone_name, node=self.node, visualizer=self.visualizer)
        self.depth_cloud = DepthCloud(drone_name=self.drone_name, node=self.node)

    def init_services(self):
        """Initialize all service clients for drone control."""
        self.arming_client = ArmingClient(drone_name=self.drone_name, node=self.node)
        self.land_client = LandClient(drone_name=self.drone_name, node=self.node)
        self.takeoff_client = TakeoffClient(drone_name=self.drone_name, node=self.node)
        self.set_mode_client = SetModeClient(drone_name=self.drone_name, node=self.node)

    def init_setpoints(self):
        """Initialize all setpoint publishers for navigation."""
        self.position_sp = PositionSetpoint(drone_name=self.drone_name, node=self.node)
        self.velocity_sp = VelocitySetpoint(drone_name=self.drone_name, node=self.node)
        self.attitude_sp = AttitudeSetpoint(drone_name=self.drone_name, node=self.node)
        self.thrust_sp = ThrustSetpoint(drone_name=self.drone_name, node=self.node)
        self.navigation_sp = NavigationSetpoints(drone_name=self.drone_name, node=self.node)

    def move_along(self, path: LineString, height: float = 2.0, speed: int = 50):
        """Move drone along a path at constant speed.
        
        Args:
            path (LineString): Path to follow in global coordinates.
            height (float): Flight height in meters.
            speed (int): Speed as percentage of maximum (0-100).
        """
        # Interrupt current path if exists
        if self.current_path is not None:
            self.logger.info("Interrupting current path for new path")
            self.velocity_sp.hover()  # Quick stop
            time.sleep(0.1)  # Brief pause for deceleration
        
        # Set new path parameters
        self.current_path = path
        self.path_height = height
        self.path_speed = min(100, max(0, speed)) / 100.0  # Clamp to 0-1
        self.path_start_time = time.time()
        self.path_progress = 0.0
        
        self.logger.info(f"Starting movement along path with {len(path.coords)} points at {speed}% speed")
    
    def abs_rotate_to(self, degree: float, system: str = 'enu'):
        """Rotate drone to absolute angle in global coordinate system.
        
        Args:
            degree (float): Target angle in degrees.
            system (str): Coordinate system ('enu' or 'ned').
        """
        self.target_yaw = degree % 360
        self.rotation_system = system.lower()
        self.rotated = False  # Mark rotation as in progress
        self.logger.info(f"Setting absolute rotation to {self.target_yaw:.1f}° in {system.upper()} system")
    
    def rotate_to(self, degree: float, system: str = 'enu'):
        """Rotate drone by relative angle from current orientation.
        
        Args:
            degree (float): Relative rotation in degrees (positive = right, negative = left).
        """
        if system.lower() == 'ned':
            current_yaw = self.imu_sensor.get_yaw_NED()
            target_yaw = (current_yaw + degree) % 360
            self.abs_rotate_to(target_yaw, 'ned')
            self.logger.info(f"Rotating {degree:.1f}° relative to current orientation")
            return
        current_yaw = self.imu_sensor.get_yaw_ENU()
        target_yaw = (current_yaw + degree) % 360
        self.abs_rotate_to(target_yaw, 'enu')
        self.logger.info(f"Rotating {degree:.1f}° relative to current orientation")
    
    def is_rotation_complete(self, tolerance: float = 2.0) -> bool:
        """Check if the drone has completed its rotation based on sensor data.
        
        Args:
            tolerance (float): Acceptable error in degrees for considering rotation complete.
        
        Returns:
            bool: True if rotation is complete or no rotation is active, False if rotating.
        """
        # If no target rotation set, rotation is "complete"
        if self.target_yaw is None:
            return True
        
        # Get current yaw from sensors
        try:
            if self.rotation_system == 'ned':
                current_yaw = self.imu_sensor.get_yaw_NED()
            else:
                current_yaw = self.imu_sensor.get_yaw_ENU()
        except (AttributeError, TypeError):
            # If sensors not available, fall back to flag
            return self.rotated
        
        # Calculate angular difference
        yaw_error = abs(self.target_yaw - current_yaw)
        
        # Handle wrap-around (e.g., 359° to 1° should be 2°, not 358°)
        if yaw_error > 180:
            yaw_error = 360 - yaw_error
        
        # Check if within tolerance
        is_complete = yaw_error <= tolerance
        
        # Update the rotated flag based on sensor check
        if is_complete and not self.rotated:
            self.rotated = True
            self.logger.debug(f"Rotation complete: reached {current_yaw:.1f}° (target: {self.target_yaw:.1f}°)")
        
        return is_complete
    
    def take_off(self, height: float) -> bool:
        """Take off to specified height at maximum safe vertical speed.
        
        This method should be called repeatedly in on_setpoint_callback (20Hz).
        It will command vertical velocity until target height is reached.
        
        Args:
            height (float): Target height in meters.

        Returns:
            bool: True if takeoff is complete, False otherwise.
        """
        # Get current position
        current_pos = self.loc_pos_sensor.get_position()
        current_height = current_pos.z
        
        # Calculate height error
        height_error = height - current_height
        
        # Check if reached target height (within tolerance)
        if abs(height_error) < 0.3:  # 30cm tolerance
            # Hover at target height
            self.velocity_sp.hover()
            self.logger.debug(f"Takeoff complete at {current_height:.1f}m (target: {height}m)")
            return True
        
        # Calculate vertical velocity
        if height_error > 0:
            # Need to go up - use maximum safe vertical speed
            vz = DroneLimits.SAFE_VERTICAL_SPEED  # Typically 5 m/s
        else:
            # Need to go down (if current height is above target)
            vz = -min(DroneLimits.SAFE_VERTICAL_SPEED, abs(height_error) * 2.0)
        # Command vertical velocity while maintaining position
        self.velocity_sp.publish_setpoint(0, 0, vz, 0)
        
        return False
    
    def stop_movement(self):
        """Stop all movement and hover in place."""
        self.current_path = None
        self.target_yaw = None
        self.rotated = True  # No active rotation
        self.velocity_sp.hover()
        self.logger.info("Stopped all movement - hovering")
    
    def update_navigation(self):
        """Update navigation state - called at high frequency by mission."""
        additional_yaw_rate = 0.0

        if self.target_yaw is not None:
            additional_yaw_rate = self._handle_rotation() 
        
        if self.current_path is not None:
            self._follow_path(additional_yaw_rate=additional_yaw_rate)
        elif self.target_yaw is not None:
            self.velocity_sp.publish_setpoint(0, 0, 0, additional_yaw_rate)
        else:
            self.velocity_sp.hover()

    
    def _handle_rotation(self) -> float:
        """Handle absolute rotation to target yaw. Returns yaw rate in radians."""
        if self.rotation_system == 'ned':
            current_yaw = self.imu_sensor.get_yaw_NED()
        else:
            current_yaw = self.imu_sensor.get_yaw_ENU()
        
        yaw_error = self.target_yaw - current_yaw
        
        # Normalize to [-180, 180]
        while yaw_error > 180:
            yaw_error -= 360
        while yaw_error < -180:
            yaw_error += 360
        
        # If close enough, stop rotating
        if abs(yaw_error) < 2.0:  # Within 2 degrees
            self.target_yaw = None
            self.rotated = True  # Mark rotation as complete
            self.logger.debug("Rotation complete")
            return 0.0 # Возвращаем нулевую скорость
        
        # Calculate rotation rate based on error (P-controller)
        max_yaw_rate_deg = math.degrees(DroneLimits.SAFE_YAW_RATE)
        yaw_rate_deg = max(-max_yaw_rate_deg, min(max_yaw_rate_deg, yaw_error * 2.0))
        
        return math.radians(yaw_rate_deg)
    
    def _follow_path(self, additional_yaw_rate: float = 0.0):
        """Follow the current path using velocity control."""
        if self.current_path is None or self.current_path.is_empty:
            return
        
        # Get current position
        current_pos = self.loc_pos_sensor.get_position()
        current_point = Point(current_pos.x, current_pos.y)
        
        # Find closest point on path
        closest_point = self.current_path.interpolate(self.current_path.project(current_point))
        
        # Calculate progress along path
        self.path_progress = self.current_path.project(current_point)
        path_length = self.current_path.length
        
        # Check if reached end of path
        if self.path_progress >= path_length - 0.5:  # Within 0.5m of end
            # Hover at end point
            end_point = Point(self.current_path.coords[-1])
            dx = end_point.x - current_pos.x
            dy = end_point.y - current_pos.y
            dz = self.path_height - current_pos.z
            
            # Use position control for precise end positioning
            if abs(dx) < 0.2 and abs(dy) < 0.2 and abs(dz) < 0.2:
                self.velocity_sp.publish_setpoint(0, 0, 0, additional_yaw_rate)
                self.logger.debug("Reached end of path - hovering")
            else:
                # Move slowly to exact end position
                vx = max(-1.0, min(1.0, dx * 2.0))
                vy = max(-1.0, min(1.0, dy * 2.0))
                vz = max(-1.0, min(1.0, dz * 2.0))
                self.velocity_sp.publish_setpoint(vx, vy, vz, additional_yaw_rate)
            return
        
        # Calculate look-ahead point
        look_ahead_distance = 2.0  # meters
        target_progress = min(path_length, self.path_progress + look_ahead_distance)
        target_point = self.current_path.interpolate(target_progress)
        
        # Calculate velocity vector towards look-ahead point
        dx = target_point.x - current_pos.x
        dy = target_point.y - current_pos.y
        dz = self.path_height - current_pos.z
        
        # Normalize and scale by speed
        horizontal_dist = math.sqrt(dx**2 + dy**2)
        if horizontal_dist > 0.1:
            max_speed = DroneLimits.SAFE_HORIZONTAL_SPEED * self.path_speed
            vx = (dx / horizontal_dist) * max_speed
            vy = (dy / horizontal_dist) * max_speed
        else:
            vx = 0
            vy = 0
        
        # Height control
        vz = max(-DroneLimits.SAFE_VERTICAL_SPEED, 
                 min(DroneLimits.SAFE_VERTICAL_SPEED, dz * 2.0))
        
        # Apply velocities
        self.velocity_sp.publish_setpoint(vx, vy, vz, additional_yaw_rate)
    
    def is_stable(self, threshold: float = 5.0) -> bool:
        """Check if drone is stable enough for scanning.

        Args:
            threshold (float, optional): Maximum allowed pitch/roll in degrees.
                                        Defaults to 5.0.

        Returns:
            bool: True if pitch and roll are within threshold, False otherwise.
        """
        pitch = abs(self.imu_sensor.get_pitch())
        roll = abs(self.imu_sensor.get_roll())
        return pitch < threshold and roll < threshold
    
    def is_at_path_end(self, tolerance: float = 0.5) -> bool:
        """Check if drone reached the end of current path.
        
        Args:
            tolerance (float): Distance tolerance in meters.
            
        Returns:
            bool: True if at path end or no path active, False if still following path.
        """
        if self.current_path is None or self.current_path.is_empty:
            return True
        
        current_pos = self.loc_pos_sensor.get_position()
        end_point = Point(self.current_path.coords[-1])
        distance_to_end = math.sqrt(
            (end_point.x - current_pos.x)**2 + 
            (end_point.y - current_pos.y)**2
        )
        
        return distance_to_end < tolerance
    
    def get_path_progress_percent(self) -> float:
        """Get progress along current path as percentage.
        
        Returns:
            float: Progress percentage (0-100), or 100 if no path active.
        """
        if self.current_path is None or self.current_path.length == 0:
            return 100.0
        
        return min(100.0, (self.path_progress / self.current_path.length) * 100)
    
    def build_path_to_point(self, position: tuple[float, float]) -> LineString:
        """Build a straight line path from current position to target point.
        
        Args:
            position (tuple[float, float]): Target point (x, y).
            
        Returns:
            LineString: Path from current position to target.
        """
        current_pos = self.loc_pos_sensor.get_position()
        return LineString([(current_pos.x, current_pos.y), (position[0], position[1])])
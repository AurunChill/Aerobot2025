#!/usr/bin/env python3

"""
Drone management class for ROS2-based aerial robotics.

Integrates sensors, services, and setpoints for drone navigation and control.
"""

import math

from   rclpy.node import Node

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
    ThrustSetpoint, NavigationSetpoints
)
from   aerobot_qr_search.visualizer import Visualizer


class Drone:
    """Central class for managing drone components in ROS2 environment.

    Handles initialization and integration of sensors, services, and setpoints
    for drone operations including navigation, sensing, and control.

    Attributes:
        drone_name (str): Unique identifier for the drone.
        node (Node): ROS2 node for communication.
        logger (Logger): Logger instance from the node.
        visualizer (Visualizer): Optional visualizer for debugging.
        imu_sensor (IMU_Sensor): IMU sensor interface.
        loc_pos_sensor (LocalPositionSensor): Local position sensor.
        magnetometer (Magnetometer): Magnetometer sensor.
        barometer (Barometer): Barometer sensor.
        gps_sensor (GPS_Sensor): GPS sensor interface.
        lidar (Lidar): Lidar sensor with visualization support.
        camera (CameraQR): Forward-facing QR camera.
        camera_down (CameraQRDown): Downward-facing QR camera.
        depth_camera (DepthCamera): Depth camera with visualization.
        depth_cloud (DepthCloud): Depth point cloud processor.
        arming_client (ArmingClient): Service client for arming.
        land_client (LandClient): Service client for landing.
        takeoff_client (TakeoffClient): Service client for takeoff.
        set_mode_client (SetModeClient): Service client for mode setting.
        position_sp (PositionSetpoint): Position setpoint publisher.
        velocity_sp (VelocitySetpoint): Velocity setpoint publisher.
        attitude_sp (AttitudeSetpoint): Attitude setpoint publisher.
        thrust_sp (ThrustSetpoint): Thrust setpoint publisher.
        navigation_sp (NavigationSetpoints): Navigation setpoints handler.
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

    def yaw_to_face(self, target_x: float, target_y: float) -> float:
        """Calculate minimal signed yaw the drone must rotate to face target.

        Computes the required yaw adjustment in ENU coordinates to point
        towards the target position.

        Args:
            target_x (float): Target X coordinate in ENU (East).
            target_y (float): Target Y coordinate in ENU (North).

        Returns:
            float: Signed angle in degrees in range [-180, 180].
                   Positive values indicate rotation towards increasing ENU yaw.
        """
        position = self.loc_pos_sensor.get_position()
        dx = target_x - position.x
        dy = target_y - position.y
        # Desired yaw (ENU) pointing to target, normalized to [0, 360)
        desired_yaw = (math.degrees(math.atan2(dy, dx)) + 360) % 360
        # Current drone yaw normalized to [0, 360)
        current_yaw = (self.imu_sensor.get_yaw_ENU() + 360) % 360
        # Minimal signed difference
        delta = desired_yaw - current_yaw
        if delta > 180:
            delta -= 360
        elif delta < -180:
            delta += 360
        return delta
#!/usr/bin/env python3

import math

from rclpy.node import Node
from shapely.geometry import LineString, Point

from aerobot_qr_search.mavros_sensors import InfoSensor
from aerobot_qr_search.mavros_lidar import Lidar
from aerobot_qr_search.mavros_cams import CameraQR, CameraQRDown, DepthCamera, DepthCloud
from aerobot_qr_search.mavros_services import ArmingClient, LandClient, SetModeClient
from aerobot_qr_search.mavros_setpoints import PositionSetpoint, VelocitySetpoint
from aerobot_qr_search.visualizer import Visualizer


class Drone:
    MAX_HORIZONTAL_SPEED = 20.0 # m/s
    MAX_VERTICAL_SPEED = 12.0 # m/s
    SAFE_HORIZONTAL_SPEED = 3.0 # m/s
    SAFE_VERTICAL_SPEED = 12.0 # m/s

    SLOW_DOWN_YAW_ANGLE = 45
    HEIGHT_ERROR_DIST = 1.0 
    YAW_ERROR_DEG = 5.0
    STABLE_ERROR_ANGLE = 5.0

    def __init__(self, drone_name: str, node: Node, visualizer: Visualizer = None):
        self.drone_name = drone_name
        self.node = node
        self.logger = node.get_logger()
        self.visualizer = visualizer
        
        # Line-based navigation state
        self.path: LineString | None = None
        self.progress: float = 0.0
        self.height: float = 0.0
        self.safe_speed: bool = False

        self.target_yaw: float = None
        self.hold_yaw: float = None
        self.yaw_system: str = None
        
        self.init_sensors()
        self.init_services()
        self.init_setpoints()

    @property
    def max_horizontal_speed(self) -> float:
        return self.MAX_HORIZONTAL_SPEED if not self.safe_speed else self.SAFE_HORIZONTAL_SPEED
    
    @property
    def max_vertical_speed(self) -> float:
        return self.MAX_VERTICAL_SPEED if not self.safe_speed else self.SAFE_VERTICAL_SPEED
    
    @property
    def at_height(self) -> bool:
        return self.height + 0.1 > self.info_sens.position.z > self.height - 0.1
    
    @property
    def ready(self) -> bool:
        return self.info_sens.data is not None
    
    @property
    def stable(self) -> bool:
        pitch_check = abs(self.info_sens.pitch) < self.STABLE_ERROR_ANGLE
        roll_check = abs(self.info_sens.roll) < self.STABLE_ERROR_ANGLE
        return pitch_check and roll_check
    
    @property
    def at_end(self) -> bool:
        point = Point(self.info_sens.position.x, self.info_sens.position.y)
        end = Point(self.path.coords[-1][0], self.path.coords[-1][1])
        dx, dy = end.x - point.x, end.y - point.y
        distance = math.sqrt(dx**2 + dy**2)
        return self.progress > 0.95 and distance < 0.5
    
    @property
    def rotated(self) -> bool:
        return self.target_yaw is None

    def init_sensors(self):
        self.info_sens = InfoSensor(drone_name=self.drone_name, node=self.node)
        self.lidar = Lidar(drone_name=self.drone_name, node=self.node, visualizer=self.visualizer)
        self.camera = CameraQR(drone_name=self.drone_name, node=self.node, visualizer=self.visualizer)
        self.camera_down = CameraQRDown(drone_name=self.drone_name, node=self.node, visualizer=self.visualizer)
        self.depth_camera = DepthCamera(drone_name=self.drone_name, node=self.node, visualizer=self.visualizer)
        self.depth_cloud = DepthCloud(drone_name=self.drone_name, node=self.node)

    def init_services(self):
        self.arming_client = ArmingClient(drone_name=self.drone_name, node=self.node)
        self.land_client = LandClient(drone_name=self.drone_name, node=self.node)
        self.set_mode_client = SetModeClient(drone_name=self.drone_name, node=self.node)

    def init_setpoints(self):
        self.position_sp = PositionSetpoint(drone_name=self.drone_name, node=self.node)
        self.velocity_sp = VelocitySetpoint(drone_name=self.drone_name, node=self.node)    

    def update_navigation(self):
        position = self.info_sens.position

        yaw_rate = 0
        if self.target_yaw or self.hold_yaw:
            yaw_rate = self._calculate_yaw()

        if abs(position.z - self.height) < self.HEIGHT_ERROR_DIST:
            vz = self.max_vertical_speed * ((self.height - position.z) / self.HEIGHT_ERROR_DIST)
        else:
            vz = self.max_vertical_speed * math.copysign(1, (self.height - position.z))

        if not self.path:
            self.velocity_sp.publish_setpoint(0, 0, vz, yaw_rate)
            return

        point = Point(position.x, position.y)

        near_dist = self.path.project(point)
        path_length = self.path.length
        next_progress = near_dist + self.max_horizontal_speed
        if next_progress >= path_length:
            next_progress = path_length
        self.progress = near_dist / path_length

        next_point = self.path.interpolate(distance=(next_progress))

        dx, dy = next_point.x - point.x, next_point.y - point.y
        distance = math.sqrt(dx**2 + dy**2)

        vx = (dx / distance) * self.max_horizontal_speed
        vy = (dy / distance) * self.max_horizontal_speed

        self.velocity_sp.publish_setpoint(vx, vy, vz, yaw_rate)

    def abs_rotate_to(self, target_deg: float, system: str = 'NED'):
        self.target_yaw = (target_deg + 180) % 360 - 180
        self.hold_yaw = self.target_yaw
        self.yaw_system = system

    def rotate_to(self, degree: float, system: str = 'NED'):
        yaw = self.info_sens.get_yaw(system=system.lower())
        self.target_yaw = (yaw + degree + 180) % 360 - 180
        self.hold_yaw = self.target_yaw
        self.yaw_system = system

    def _calculate_yaw(self):
        yaw = (self.info_sens.get_yaw(system=self.yaw_system.lower()) + 180) % 360 - 180
        self.logger.info(f"Rotating: current={yaw:.1f}°, target={self.hold_yaw:.1f}°")

        k = 1
        if yaw + self.SLOW_DOWN_YAW_ANGLE > self.hold_yaw > yaw - self.SLOW_DOWN_YAW_ANGLE:
            k = max(0.6, abs(self.hold_yaw - yaw) / self.SLOW_DOWN_YAW_ANGLE)

        if yaw + self.YAW_ERROR_DEG > self.hold_yaw > yaw - self.YAW_ERROR_DEG:
            self.target_yaw = None

        if 0 <= self.hold_yaw < 360:
            return -math.radians(((self.hold_yaw - yaw + 180) % 360) - 180) * k
        return -math.radians(self.hold_yaw - yaw) * k

    def build_path_to_point(self, position: tuple[float, float]) -> LineString:
        current_pos = self.info_sens.position
        return LineString([(current_pos.x, current_pos.y), (position[0], position[1])])

    def build_path_from_point_to_point(
            self, start_point: tuple[float, float], end_point: tuple[float, float]) -> LineString:
        return LineString([(start_point[0], start_point[1]), (end_point[0], end_point[1])])
#!/usr/bin/env python3

import math

from rclpy.node import Node
from shapely.geometry import LineString, Point

from aerobot_qr_search.mavros_sensors import InfoSensor, VelocitySensor
from aerobot_qr_search.mavros_lidar import Lidar
from aerobot_qr_search.mavros_cams import CameraQR, CameraQRDown
from aerobot_qr_search.mavros_services import ArmingClient, LandClient, SetModeClient
from aerobot_qr_search.mavros_setpoints import PositionSetpoint, VelocitySetpoint
from aerobot_qr_search.logger import CustomDroneLogger
from aerobot_qr_search.visualizer import Visualizer


class Drone:
    MAX_HORIZONTAL_SPEED = 20.0 # m/s
    MAX_VERTICAL_SPEED = 12.0 # m/s
    SAFE_HORIZONTAL_SPEED = 2.0 # m/s
    SAFE_VERTICAL_SPEED = 2.0 # m/s

    SLOW_DOWN_YAW_ANGLE = 45
    HEIGHT_ERROR_DIST = 1.0 
    YAW_ERROR_DEG = 5.0
    STABLE_ERROR_ANGLE = 5.0
    NEAR_DIST_GAP_ERROR = 1.5 # m  
    PROGRESS_GAP_ERROR = 0.25


    SWITCH_SETPOINT_TYPE_PROGRESS = 0.9
    STRAIGHTNESS_THRESHOLD_ANGLE = 35.0
    STRAIGHT_CONFIDENCE = 0.8

    def __init__(self, drone_name: str, node: Node, visualizer: Visualizer = None):
        self.drone_name = drone_name
        self.node = node
        self.logger = CustomDroneLogger(ros_logger=node.get_logger(), drone_name=drone_name)
        self.visualizer = visualizer
        
        self._path: LineString | Point | None = None
        self.progress: float = 0.0
        self.height: float = 0.0
        self.safe_speed: bool = False

        self.target_yaw: float = None
        self.hold_yaw: float = None
        self.yaw_system: str = 'NED'

        self._end_point_dist: float = None
        
        self.init_sensors()
        self.init_services()
        self.init_setpoints()

    @property
    def path(self) -> LineString | Point | None:
        return self._path

    @path.setter
    def path(self, path: LineString | Point | None):
        self._path = path
        self.progress = 0.0

        if isinstance(self._path, Point):
            position = self.info_sens.position
            point = Point(position.x, position.y)
            dx, dy = self._path.x - point.x, self._path.y - point.y
            self._end_point_dist = math.sqrt(dx**2 + dy**2)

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

        end = self.path
        if isinstance(self.path, LineString):
            end = Point(self.path.coords[-1][0], self.path.coords[-1][1])

        dx, dy = end.x - point.x, end.y - point.y
        distance = math.sqrt(dx**2 + dy**2)
        return self.progress > 0.9 and distance < 0.5
    
    @property
    def rotated(self) -> bool:
        return self.target_yaw is None

    def init_sensors(self):
        self.info_sens = InfoSensor(drone_name=self.drone_name, node=self.node)
        self.velocity_sens = VelocitySensor(drone_name=self.drone_name, node=self.node)
        self.lidar = Lidar(drone_name=self.drone_name, node=self.node, visualizer=self.visualizer)
        self.camera = CameraQR(drone_name=self.drone_name, node=self.node, visualizer=self.visualizer)
        self.camera_down = CameraQRDown(drone_name=self.drone_name, node=self.node, visualizer=self.visualizer)

    def init_services(self):
        self.arming_client = ArmingClient(drone_name=self.drone_name, node=self.node)
        self.land_client = LandClient(drone_name=self.drone_name, node=self.node)
        self.set_mode_client = SetModeClient(drone_name=self.drone_name, node=self.node)

    def init_setpoints(self):
        self.position_sp = PositionSetpoint(drone_name=self.drone_name, node=self.node)
        self.velocity_sp = VelocitySetpoint(drone_name=self.drone_name, node=self.node)    

    def update_navigation(self):
        position = self.info_sens.position
        
        if isinstance(self.path, Point):
            dx, dy = self.path.x - position.x, self.path.y - position.y
            dist = math.sqrt(dx**2 + dy**2)
            self.progress = (self._end_point_dist - dist) / self._end_point_dist
            yaw = 0
            if self.hold_yaw:
                yaw = (90.0 - self.hold_yaw) % 360.0 if self.yaw_system.lower() == 'ned' else self.hold_yaw
            self.position_sp.publish(self.path.x, self.path.y, self.height, math.radians(yaw))
            return

        yaw_rate = self._calculate_yaw() if self.target_yaw or self.hold_yaw else 0
        
        height_error = self.height - position.z
        if abs(height_error) < self.HEIGHT_ERROR_DIST:
            eval_f = max if height_error > 0 else min
            vz = eval_f(1, self.max_vertical_speed * (height_error / self.HEIGHT_ERROR_DIST))
        else:
            vz = self.max_vertical_speed * math.copysign(1, height_error)
        
        if not self.path:
            self.velocity_sp.publish(0, 0, vz, yaw_rate)
            return
        
        path_length = self.path.length

        if path_length < 1e-6:
            self.velocity_sp.publish(vx=0, vy=0, vz=vz, yaw_rate=yaw_rate)
            return
        
        point = Point(position.x, position.y)
        
        current_target_dist = self.progress * path_length
        target_point = self.path.interpolate(distance=current_target_dist)

        dx_to_target, dy_to_target = target_point.x - point.x, target_point.y - point.y
        distance_to_target = math.sqrt(dx_to_target**2 + dy_to_target**2)

        look_ahead_buffer = 3.0
        slowdown_dist = 1.0
        speed_factor = max(0.05, min(1.0, (look_ahead_buffer - distance_to_target) / (look_ahead_buffer - slowdown_dist)))
        
        dt = 0.05
        distance_step = self.max_horizontal_speed * speed_factor * dt

        next_target_dist = current_target_dist + distance_step
        self.progress = min(next_target_dist / path_length, 1.0)
        
        next_point = self.path.interpolate(distance=next_target_dist)

        dx, dy = next_point.x - point.x, next_point.y - point.y
        distance_to_next_point = math.sqrt(dx**2 + dy**2)
        
        if distance_to_next_point > 0.1:
            vx = (dx / distance_to_next_point) * self.max_horizontal_speed
            vy = (dy / distance_to_next_point) * self.max_horizontal_speed
        else:
            vx, vy = 0.0, 0.0

        straightness = self.path_straightness_factor(path=self.path, angle_threshold=self.STRAIGHTNESS_THRESHOLD_ANGLE)
        if straightness > self.STRAIGHT_CONFIDENCE or self.progress > self.SWITCH_SETPOINT_TYPE_PROGRESS:
            yaw = 0
            if self.hold_yaw:
                yaw = (90.0 - self.hold_yaw) % 360.0 if self.yaw_system.lower() == 'ned' else self.hold_yaw
            x, y, z = self.path.coords[-1][0], self.path.coords[-1][1], self.height
            self.position_sp.publish(x=x, y=y, z=z, yaw=math.radians(yaw))
            return

        self.velocity_sp.publish(vx, vy, vz, yaw_rate)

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
        
        angle_diff = self.hold_yaw - yaw
        angle_diff = (angle_diff + 180) % 360 - 180
        
        k = 1
        if abs(angle_diff) < self.SLOW_DOWN_YAW_ANGLE:
            k = max(0.85, abs(angle_diff) / self.SLOW_DOWN_YAW_ANGLE)
        
        if abs(angle_diff) < self.YAW_ERROR_DEG:
            self.target_yaw = None
            return 0.0
        
        return -math.radians(angle_diff) * k

    def build_path_to_point(self, position: tuple[float, float]) -> LineString:
        current_pos = self.info_sens.position
        return LineString([(current_pos.x, current_pos.y), (position[0], position[1])])

    def build_path_from_point_to_point(
            self, start_point: tuple[float, float], end_point: tuple[float, float]) -> LineString:
        return LineString([(start_point[0], start_point[1]), (end_point[0], end_point[1])])
    
    def path_straightness_factor(self, path: LineString, angle_threshold: float = 20.0) -> float:
        """
        Evaluates the straightness of a path from 0 to 1.
        
        Args:
            path: LineString to analyze
            angle_threshold: Angle threshold in degrees (default 20°)
        
        Returns:
            float: 1.0 = perfectly straight, 0.0 = contains bends > angle_threshold
        """
        if path.is_empty or len(path.coords) < 1.5:
            return 1.0
        
        coords = list(path.coords)
        max_deviation = 0.0
        
        for i in range(1, len(coords) - 1):
            v1 = (coords[i][0] - coords[i-1][0], coords[i][1] - coords[i-1][1])
            v2 = (coords[i+1][0] - coords[i][0], coords[i+1][1] - coords[i][1])
            
            len1 = math.sqrt(v1[0]**2 + v1[1]**2)
            len2 = math.sqrt(v2[0]**2 + v2[1]**2)
            
            if len1 > 0.1 and len2 > 0.1:
                cos_angle = (v1[0]*v2[0] + v1[1]*v2[1]) / (len1 * len2)
                cos_angle = max(-1, min(1, cos_angle))
                
                angle = math.degrees(math.acos(abs(cos_angle)))
                deviation_angle = 180 - angle
                
                max_deviation = max(max_deviation, deviation_angle)
        
        if max_deviation > angle_threshold:
            return 0.0
        
        return 1.0 - (max_deviation / angle_threshold)

    def move_forward(self, speed: float):
        """
        Move the drone forward in the direction of its current yaw using velocity setpoints.

        Args:
            speed (float): Speed in m/s (positive = forward, negative = backward).
        """
        speed = max(-self.max_horizontal_speed, min(self.max_horizontal_speed, speed))

        yaw_deg = self.info_sens.get_yaw('ENU')
        yaw_rad = math.radians(yaw_deg)

        vx = speed * math.cos(yaw_rad)
        vy = speed * math.sin(yaw_rad)
        # this part regulates pitch. It makes drone more stable, but requires a position sensor
        current_z = self.info_sens.position.z
        height_error = self.height - current_z
        if abs(height_error) < self.HEIGHT_ERROR_DIST:
            vz = (self.max_vertical_speed * (height_error / self.HEIGHT_ERROR_DIST)
                  if abs(height_error) > 0.1 else 0.0)
        else:
            vz = self.max_vertical_speed * math.copysign(1, height_error)

        yaw_rate = self._calculate_yaw()
        self.velocity_sp.publish(vx=vx, vy=vy, vz=vz, yaw_rate=yaw_rate)

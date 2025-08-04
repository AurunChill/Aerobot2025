import math

from rclpy.node import Node

from aerobot_qr_search.mavros_sensors import \
    IMU_Sensor, Magnetometer, Barometer, GPS_Sensor, \
    LocalPositionSensor
from aerobot_qr_search.mavros_lidar import Lidar
from aerobot_qr_search.mavros_cams import CameraQR, CameraQRDown, DepthCamera, DepthCloud
from aerobot_qr_search.mavros_services import  \
    ArmingClient, LandClient, TakeoffClient, SetModeClient
from aerobot_qr_search.mavros_setpoints import \
    PositionSetpoint, VelocitySetpoint, AttitudeSetpoint, \
    ThrustSetpoint, NavigationSetpoints
from aerobot_qr_search.waypoints import WayPoint


class Drone:
    def __init__(self, drone_name: str, node: Node):
        self.drone_name = drone_name
        self.node = node
        self.logger = node.get_logger()
        self.init_sensors()
        self.init_services()
        self.init_setpoints()

    def init_sensors(self):
        self.imu_sensor      = IMU_Sensor(drone_name=self.drone_name, node=self.node)
        self.loc_pos_sensor  = LocalPositionSensor(drone_name=self.drone_name, node=self.node)
        self.magnetometer    = Magnetometer(drone_name=self.drone_name, node=self.node)
        self.barometer       = Barometer(drone_name=self.drone_name, node=self.node)
        self.gps_sensor      = GPS_Sensor(drone_name=self.drone_name, node=self.node)
        self.lidar           = Lidar(drone_name=self.drone_name, node=self.node)
        self.camera          = CameraQR(drone_name=self.drone_name, node=self.node)
        self.camera_down     = CameraQRDown(drone_name=self.drone_name, node=self.node)
        self.depth_camera    = DepthCamera(drone_name=self.drone_name, node=self.node)
        self.depth_cloud     = DepthCloud(drone_name=self.drone_name, node=self.node)

    def init_services(self):
        self.arming_client   = ArmingClient(drone_name = self.drone_name, node=self.node)
        self.land_client     = LandClient(drone_name = self.drone_name, node=self.node)
        self.takeoff_client  = TakeoffClient(drone_name = self.drone_name, node=self.node)
        self.set_mode_client = SetModeClient(drone_name = self.drone_name, node=self.node)

    def init_setpoints(self):
        self.position_sp     = PositionSetpoint(drone_name=self.drone_name, node=self.node)
        self.velocity_sp     = VelocitySetpoint(drone_name=self.drone_name, node=self.node)
        self.attitude_sp     = AttitudeSetpoint(drone_name=self.drone_name, node=self.node)
        self.thrust_sp       = ThrustSetpoint(drone_name=self.drone_name, node=self.node)
        self.navigation_sp   = NavigationSetpoints(drone_name=self.drone_name, node=self.node)
    
    def convert_waypoints_to_global(self, waypoints: list[WayPoint]) -> list[WayPoint]:
        """Converts local waypoints to global waypoints"""
        drone_yaw_deg = self.imu_sensor.get_yaw_ENU()
        drone_position = self.loc_pos_sensor.get_position()
        yaw_rad = math.radians(drone_yaw_deg)
        cos_yaw = math.cos(yaw_rad)
        sin_yaw = math.sin(yaw_rad)
        global_waypoints = []
        for waypoint in waypoints:
            global_x = drone_position.x + waypoint.x * cos_yaw - waypoint.y * sin_yaw
            global_y = drone_position.y + waypoint.x * sin_yaw + waypoint.y * cos_yaw
            global_waypoint = WayPoint(
                x=global_x, y=global_y, z=waypoint.z, 
                relative_yaw_deg=waypoint.relative_yaw_deg, 
                hold_time_seconds=waypoint.hold_time_seconds
            )
            global_waypoints.append(global_waypoint)
        return global_waypoints
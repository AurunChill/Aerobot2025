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
from aerobot_qr_search.visualizer import Visualizer


class Drone:
    def __init__(self, drone_name: str, node: Node, visualizer: Visualizer = None):
        self.drone_name = drone_name
        self.node = node
        self.logger = node.get_logger()
        self.visualizer = visualizer
        self.init_sensors()
        self.init_services()
        self.init_setpoints()

    def init_sensors(self):
        self.imu_sensor      = IMU_Sensor(drone_name=self.drone_name, node=self.node)
        self.loc_pos_sensor  = LocalPositionSensor(drone_name=self.drone_name, node=self.node)
        self.magnetometer    = Magnetometer(drone_name=self.drone_name, node=self.node)
        self.barometer       = Barometer(drone_name=self.drone_name, node=self.node)
        self.gps_sensor      = GPS_Sensor(drone_name=self.drone_name, node=self.node)
        self.lidar           = Lidar(drone_name=self.drone_name, node=self.node, visualizer=self.visualizer)
        self.camera          = CameraQR(drone_name=self.drone_name, node=self.node, visualizer=self.visualizer)
        self.camera_down     = CameraQRDown(drone_name=self.drone_name, node=self.node, visualizer=self.visualizer)
        self.depth_camera    = DepthCamera(drone_name=self.drone_name, node=self.node, visualizer=self.visualizer)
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

    def is_stable(self, threshold: float = 5.0) -> bool:
        """Check if drone is stable enough for scanning"""
        pitch = abs(self.imu_sensor.get_pitch())
        roll = abs(self.imu_sensor.get_roll())
        return pitch < threshold and roll < threshold

    def yaw_to_face(self, target_x: float, target_y: float) -> float:
        """
        Calculate minimal signed yaw (degrees) the drone must rotate to face (target_x, target_y)
        in ENU coordinates.

        Returns:
            float: signed angle in degrees in range [-180, 180].
                Positive -> rotate towards increasing ENU yaw.
        """
        position = self.loc_pos_sensor.get_position()
        dx = target_x - position.x
        dy = target_y - position.y
        # desired yaw (ENU) pointing to target, normalized to [0, 360)
        desired_yaw = (math.degrees(math.atan2(dy, dx)) + 360) % 360
        # current drone yaw normalized to [0, 360)
        current_yaw = (self.imu_sensor.get_yaw_ENU() + 360) % 360
        # minimal signed difference
        delta = desired_yaw - current_yaw
        if delta > 180:
            delta -= 360
        elif delta < -180:
            delta += 360

        return delta
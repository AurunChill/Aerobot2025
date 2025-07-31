from rclpy.node import Node

from aerobot_qr_search.aerobot_qr_search.mavros_sensors import \
    IMU_Sensor, Magnetometer, Barometer, GPS_Sensor, \
    LocalPositionSensor
from aerobot_qr_search.mavros_lidar import Lidar
from aerobot_qr_search.mavros_cams import Camera, CameraDown, DepthCamera, DepthCloud
from aerobot_qr_search.aerobot_qr_search.mavros_services import  \
    ArmingClient, LandClient, TakeoffClient, SetModeClient
from aerobot_qr_search.aerobot_qr_search.mavros_setpoints import \
    PositionSetpoint, VelocitySetpoint, AttitudeSetpoint, \
    ThrustSetpoint, NavigationSetpoints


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
        self.camera          = Camera(drone_name=self.drone_name, node=self.node)
        self.camera_down     = CameraDown(drone_name=self.drone_name, node=self.node)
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
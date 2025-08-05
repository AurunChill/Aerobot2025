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

    def local_to_global(
        self,
        x: float,
        y: float,
        frame: str = "ENU"
    ) -> tuple[float, float]:
        """
        Convert a single local (x, y) to global (x, y):
         - frame="ENU" (default): x→east, y→north
         - frame="NED":  x→forward (north), y→right (east)
        """
        pos = self.loc_pos_sensor.get_position()
        if frame == "ENU":
            yaw_deg = self.imu_sensor.get_yaw_ENU()
            yaw_rad = math.radians(yaw_deg)
            c, s = math.cos(yaw_rad), math.sin(yaw_rad)
            gx = pos.x + x*c - y*s
            gy = pos.y + x*s + y*c

        elif frame == "NED":
            # 0° = north, +CW
            yaw_deg = self.imu_sensor.get_yaw_NED()
            yaw_rad = math.radians(yaw_deg)
            c, s = math.cos(yaw_rad), math.sin(yaw_rad)
            # local x = forward=north, y = right=east
            # project north & east into global ENU:
            gx = pos.x + x*s + y*c   # east
            gy = pos.y + x*c - y*s   # north

        else:
            raise ValueError(f"Unknown frame '{frame}'")

        return gx, gy

    def convert_waypoints_to_global(
        self,
        waypoints: list[WayPoint],
        frame: str = "ENU"
    ) -> list[WayPoint]:
        """
        Converts a list of local waypoints into global waypoints.
        frame="ENU" by default; pass frame="NED" if x=forward (north), y=right (east).
        """
        pos = self.loc_pos_sensor.get_position()
        if frame == "ENU":
            yaw_deg = self.imu_sensor.get_yaw_ENU()
        else:
            yaw_deg = self.imu_sensor.get_yaw_NED()
        yaw_rad = math.radians(yaw_deg)
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)

        global_wps: list[WayPoint] = []
        for wp in waypoints:
            x, y = wp.x, wp.y
            if frame == "ENU":
                gx = pos.x + x*c - y*s
                gy = pos.y + x*s + y*c
            else:  # NED
                gx = pos.x + x*s + y*c
                gy = pos.y + x*c - y*s

            global_wps.append(
                WayPoint(
                    x=gx,
                    y=gy,
                    z=wp.z,
                    relative_yaw_deg=wp.relative_yaw_deg,
                    hold_time_seconds=wp.hold_time_seconds
                )
            )
        return global_wps
    
    def yaw_to_face(self,
        drone_x: float, drone_y: float,
        target_x: float, target_y: float,
        current_yaw: float
    ) -> float:
        """
        Calculate yaw to face target
        """
        drone_x, drone_y = self.loc_pos_sensor.get_position()
        dx, dy = target_x - drone_x, target_y - drone_y
        desired_yaw = math.degrees(math.atan2(dy, dx))
        delta = desired_yaw - current_yaw
        while delta > 180:
            delta -= 360
        while delta < -180:
            delta += 360
        return delta
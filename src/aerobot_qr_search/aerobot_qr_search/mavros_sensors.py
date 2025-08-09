import math
import pytz
from datetime import datetime
from abc import ABC, abstractmethod

from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from mavros_msgs.msg import Altitude
from sensor_msgs.msg import Imu, MagneticField, NavSatFix, LaserScan
from geometry_msgs.msg import Vector3, Quaternion, PoseStamped
from builtin_interfaces.msg import Time
import matplotlib.pyplot as plt


sensor_qos = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT, # UDP
    history=HistoryPolicy.KEEP_LAST, # only store up to N samples
    depth=5, # store last 5 samples
    durability=DurabilityPolicy.VOLATILE # no attempt is made to persist samples
)


class MavrosSensor(ABC):
    TOPIC: str
    msg_type: type

    def __init__(self, drone_name: str, node: Node):
        self.node = node
        self.drone_name = drone_name
        self.data = None
        self.logger = self.node.get_logger()
        
        
        # Create subscriber with QoS profile
        self.subscription = node.create_subscription(
            self.msg_type,
            self.drone_name + self.TOPIC,
            self.subscribe_callback,
            sensor_qos
        )
        
        self.logger.info(f'Subscribed to {self.drone_name + self.TOPIC}')

    @abstractmethod
    def subscribe_callback(self, data):
        """Abstract callback method for subscription"""
        pass

class LocalPositionSensor(MavrosSensor):
    TOPIC = '/mavros/local_position/pose'
    msg_type = PoseStamped

    def __init__(self, drone_name: str, node: Node):
        super().__init__(drone_name=drone_name, node=node)
    
    def get_position(self) -> Vector3:
        """Returns position in m:
        x: float
        y: float
        z: float"""
        return self.data.pose.position
    
    def get_orientation(self) -> Quaternion:
        """Returns orientation in quaternion:
        x: float
        y: float
        z: float
        w: float"""
        return self.data.pose.orientation
    
    def print_full_info(self):
        """Prints full local position data"""
        self.logger.info('-' * 50)
        self.logger.info('LOCAL POSITION DATA')
        self.logger.info(str(self))
        self.logger.info('-' * 50)
    
    def __str__(self):
        """Returns local position data in readable format"""
        position = self.get_position()
        orientation = self.get_orientation()
        return f'Position: x={position.x:.2f}, y={position.y:.2f}, z={position.z:.2f}\n' \
            f'Orientation: x={orientation.x:.2f}, y={orientation.y:.2f}, z={orientation.z:.2f}, w={orientation.w:.2f}'
    
    def subscribe_callback(self, data: NavSatFix):
        self.data = data
        # self.print_full_info()

class IMU_Sensor(MavrosSensor):
    TOPIC = '/mavros/imu/data'
    msg_type = Imu

    def __init__(self, drone_name: str, node: Node):
        super().__init__(drone_name=drone_name, node=node)

    def get_time(self) -> Time:
        """Returns time in seconds and nanoseconds:
        sec: int
        nanosec: int"""
        return self.data.header.stamp
    
    def get_time_readable(self, timezone_offset: int = 3) -> str:
        """Returns time in readable format"""
        unix_time = self.data.header.stamp.sec
        utc_time = datetime.fromtimestamp(timestamp=unix_time)
        time_zone_offset = pytz.FixedOffset(offset=timezone_offset * 1) # Set 60 if drone returns UTC+0 
        local_time = utc_time.replace(tzinfo = pytz.utc).astimezone(tz=time_zone_offset)
        return local_time.strftime('%H:%M:%S %d:%m:%Y') + f' (UTC{timezone_offset:+03d})'
    
    def get_linear_acceleration(self) -> Vector3:
        """Returns linear acceleration in m/s^2:
        x: float
        y: float
        z: float"""
        return self.data.linear_acceleration
    
    def get_angular_velocity(self) -> Vector3:
        """Returns angular velocity in rad/s:
        x: float
        y: float
        z: float"""
        return self.data.angular_velocity
    
    def get_orientation(self) -> Quaternion:
        """Returns orientation in quaternion:
        x: float
        y: float
        z: float
        w: float"""
        return self.data.orientation
    
    
    def get_yaw_NED(self) -> float:
        """Returns yaw in degrees
        0° - north, 90° - east, 180° - south, 270° - west"""
        yaw_deg = self.get_yaw_ENU()
        # ENU to NED
        # System	X axis	Y axis	Z axis	
        # ENU	    East	North	Up	    0° → East, 90° → North	
        # NED	    North	East	Down	0° → North, 90° → East
        yaw_ned = (90 - yaw_deg) % 360
        return yaw_ned
    
    def get_yaw_ENU(self) -> float:
        orientation = self.get_orientation()
        x, y, z, w = orientation.x, orientation.y, orientation.z, orientation.w
        t0 = +2.0 * (w * z + x * y)
        t1 = +1.0 - 2.0 * (y * y + z * z)
        yaw_rad = math.atan2(t0, t1)
        yaw_deg = math.degrees(yaw_rad)
        if yaw_deg < 0:
            yaw_deg += 360
        return yaw_deg
    
    def get_pitch(self) -> float:
        """Returns pitch in degrees (rotation around Y axis)
        Positive: nose up, Negative: nose down
        Range: -90° to +90°"""
        orientation = self.get_orientation()
        x, y, z, w = orientation.x, orientation.y, orientation.z, orientation.w
        # Calculate pitch
        sinp = 2.0 * (w * y - z * x)
        # Check for gimbal lock
        if abs(sinp) >= 1:
            pitch_rad = math.copysign(math.pi / 2, sinp)  # Use ±90 degrees if out of range
        else:
            pitch_rad = math.asin(sinp)
        pitch_deg = math.degrees(pitch_rad)
        return pitch_deg

    def get_roll(self) -> float:
        """Returns roll in degrees (rotation around X axis)
        Positive: right wing down, Negative: left wing down
        Range: -180° to +180°"""
        orientation = self.get_orientation()
        x, y, z, w = orientation.x, orientation.y, orientation.z, orientation.w
        # Calculate roll
        sinr_cosp = 2.0 * (w * x + y * z)
        cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
        roll_rad = math.atan2(sinr_cosp, cosr_cosp)
        roll_deg = math.degrees(roll_rad)
        return roll_deg

    def subscribe_callback(self, data: Imu):
        """Callback function for IMU data subscription"""
        self.data = data
        # self.print_full_info() 

    def print_full_info(self):
        """Prints full IMU data"""
        self.logger.info('-' * 50)
        self.logger.info('IMU DATA')
        self.logger.info(str(self))
        self.logger.info('-' * 50)

    def __str__(self) -> str:
        """Returns IMU data in readable format"""
        time_readable = self.get_time_readable()
        linear_acceleration = self.get_linear_acceleration()
        angular_velocity = self.get_angular_velocity()
        orientation = self.get_orientation()
        return f'Time: {time_readable}\n' \
               f'Linear Acceleration: {linear_acceleration.x:.2f}, {linear_acceleration.y:.2f}, {linear_acceleration.z:.2f}\n' \
               f'Angular Velocity: {angular_velocity.x:.2f}, {angular_velocity.y:.2f}, {angular_velocity.z:.2f}\n' \
               f'Orientation: {orientation.x:.2f}, {orientation.y:.2f}, {orientation.z:.2f}, {orientation.w:.2f}\n' \
               f'Quaternion cource: {self.get_yaw_NED():.2f}°'


class Magnetometer(MavrosSensor):
    TOPIC = '/mavros/imu/mag'
    msg_type = MagneticField
    def __init__(self, drone_name: str, node: Node):
        super().__init__(drone_name=drone_name, node=node)

    def get_magnetic_field(self) -> Vector3:
        """Returns magnetic field in Tesla:
        x: float
        y: float
        z: float"""
        return self.data.magnetic_field
    
    def get_heading(self) -> float:
        """Returns heading in degrees
        0° - north, 90° - east, 180° - south, 270° - west"""
        mag_field = self.get_magnetic_field()
        heading_rad = math.atan2(mag_field.y, mag_field.x)
        heading_deg = math.degrees(heading_rad)
        if heading_deg < 0:
            heading_deg += 360
        return heading_deg
    
    def print_full_info(self):
        """Prints full magnetometer data"""
        self.logger.info('-' * 50)
        self.logger.info('MAGNETOMETER DATA')
        self.logger.info(str(self))
        self.logger.info('-' * 50)
    
    def __str__(self) -> str:
        """Returns magnetometer data in readable format"""
        mag_field = self.get_magnetic_field()
        heading = self.get_heading()
        return f'Magnetic Field: {mag_field.x:.2f}, {mag_field.y:.2f}, {mag_field.z:.2f}\n' \
               f'Heading: {heading:.2f}°'
    
    def subscribe_callback(self, data: MagneticField):
        self.data = data
        # self.print_full_info()


class Barometer(MavrosSensor):
    TOPIC = '/mavros/altitude'
    msg_type = Altitude
    def __init__(self, drone_name: str, node: Node):
        super().__init__(drone_name=drone_name, node=node)

    def get_relative_altitude(self) -> float:
        """Returns relative altitude in meters"""
        return self.data.relative
    
    def get_asml_altitude(self) -> float:
        """Returns absolute altitude in meters"""
        return self.data.amsl
    
    def print_full_info(self):
        """Prints full barometer data"""
        self.logger.info('-' * 50)
        self.logger.info('BAROMETER DATA')
        self.logger.info(str(self))
        self.logger.info('-' * 50)
    
    def __str__(self) -> str:
        """Returns barometer data in readable format"""
        relative_altitude = self.get_relative_altitude()
        absolute_altitude = self.get_asml_altitude()
        return f'Relative Altitude: {relative_altitude:.2f} m\n' \
               f'Absolute Altitude: {absolute_altitude:.2f} m'

    def subscribe_callback(self, data: Altitude):
        self.data = data
        # self.print_full_info()


class GPS_Sensor(MavrosSensor):
    TOPIC = '/mavros/global_position/global'
    msg_type = NavSatFix

    def __init__(self, drone_name: str, node: Node):
        super().__init__(drone_name=drone_name, node=node)

    def get_latitude(self) -> float:
        """Returns latitude in degrees"""
        return self.data.latitude
    
    def get_longitude(self) -> float:
        """Returns longitude in degrees"""
        return self.data.longitude
    
    def get_altitude(self) -> float:
        """Returns altitude in meters"""
        return self.data.altitude
    
    def print_full_info(self):
        """Prints full GPS data"""
        self.logger.info('-' * 50)
        self.logger.info('GPS DATA')
        self.logger.info(str(self))
        self.logger.info('-' * 50)
    
    def __str__(self) -> str:
        """Returns GPS data in readable format"""
        latitude = self.get_latitude()
        longitude = self.get_longitude()
        altitude = self.get_altitude()
        return f'Latitude: {latitude:.6f}\n' \
               f'Longitude: {longitude:.6f}\n' \
               f'Altitude: {altitude:.2f} m'
    
    def subscribe_callback(self, data: NavSatFix):
        self.data = data
        # self.print_full_info()

import math
from abc import ABC, abstractmethod

import pytz
from datetime import datetime

from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from mavros_msgs.msg import Altitude
from sensor_msgs.msg import Imu, MagneticField, NavSatFix
from geometry_msgs.msg import Vector3, Quaternion
from std_msgs.msg import Float64
from builtin_interfaces.msg import Time


sensor_qos = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT, # UDP
    history=HistoryPolicy.KEEP_LAST, # only store up to N samples
    depth=5, # store last 5 samples
    durability=DurabilityPolicy.VOLATILE # no attempt is made to persist samples
)


class MavrosSensor(ABC):
    TOPIC: str
    msg_type: type

    @abstractmethod
    def subscribe_callback(self, data):
        pass


class IMU_Sensor(MavrosSensor):
    TOPIC = '/mavros/imu/data'
    def __init__(self):
        self.msg_type = Imu
        self.data: Imu = None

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
    
    def get_yaw(self) -> float:
        """Returns yaw in degrees
        0° - north, 90° - east, 180° - south, 270° - west"""
        orientation = self.get_orientation()
        x, y, z, w = orientation.x, orientation.y, orientation.z, orientation.w
        t0 = +2.0 * (w * z + x * y)
        t1 = +1.0 - 2.0 * (y * y + z * z)
        yaw_rad = math.atan2(t0, t1)
        yaw_deg = math.degrees(yaw_rad)
        if yaw_deg < 0:
            yaw_deg += 360
        # ENU to NED
        # System	X axis	Y axis	Z axis	
        # ENU	    East	North	Up	    0° → East, 90° → North	
        # NED	    North	East	Down	0° → North, 90° → East
        yaw_ned = (90 - yaw_deg) % 360
        return yaw_ned

    def subscribe_callback(self, data: Imu):
        """Callback function for IMU data subscription"""
        self.data = data
        # self.print_full_info() 

    def print_full_info(self):
        """Prints full IMU data"""
        print('-' * 50)
        print('IMU DATA')
        print(self)
        print('-' * 50)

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
               f'Quaternion cource: {self.get_yaw():.2f}°'


class Magnetometer(MavrosSensor):
    TOPIC = '/mavros/imu/mag'
    def __init__(self):
        self.msg_type = MagneticField
        self.data: MagneticField = None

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
        print('-' * 50)
        print('MAGNETOMETER DATA')
        print(self)
        print('-' * 50)
    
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
    def __init__(self):
        self.msg_type = Altitude
        self.data: Altitude = None

    def get_relative_altitude(self) -> float:
        """Returns relative altitude in meters"""
        return self.data.relative
    
    def get_asml_altitude(self) -> float:
        """Returns absolute altitude in meters"""
        return self.data.amsl
    
    def print_full_info(self):
        """Prints full barometer data"""
        print('-' * 50)
        print('BAROMETER DATA')
        print(self)
        print('-' * 50)
    
    def __str__(self) -> str:
        """Returns barometer data in readable format"""
        relative_altitude = self.get_relative_altitude()
        absolute_altitude = self.get_asml_altitude()
        return f'Relative Altitude: {relative_altitude:.2f} m\n' \
               f'Absolute Altitude: {absolute_altitude:.2f} m'

    def subscribe_callback(self, data: Altitude):
        self.data = data
        self.print_full_info()


class GPS_Sensor(MavrosSensor):
    TOPIC = '/mavros/global_position/global'
    def __init__(self):
        self.msg_type = NavSatFix
        self.data: NavSatFix = None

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
        print('-' * 50)
        print('GPS DATA')
        print(self)
        print('-' * 50)
    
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
        self.print_full_info()
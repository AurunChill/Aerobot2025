#!/usr/bin/env python3

"""MAVROS sensor subscribers.

Provides thin, typed wrappers around common MAVROS sensor topics (IMU,
magnetometer, GPS, local position and barometer). Each wrapper creates a
subscriber with a consistent QoS profile and exposes convenient accessors
to the most commonly used fields of the underlying ROS messages.
"""

from   abc import ABC, abstractmethod
from   datetime import datetime
import math
import pytz
from   typing import Optional

from   builtin_interfaces.msg import Time
from   geometry_msgs.msg import Vector3, Quaternion, PoseStamped
from   mavros_msgs.msg import Altitude
from   rclpy.node import Node
from   rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from   sensor_msgs.msg import Imu, MagneticField, NavSatFix


# QoS profile for sensors: best-effort, small buffer, volatile durability.
sensor_qos = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,  # UDP-like
    history=HistoryPolicy.KEEP_LAST,            # only store up to N samples
    depth=5,                                    # store last 5 samples
    durability=DurabilityPolicy.VOLATILE        # do not persist samples
)


class MavrosSensor(ABC):
    """Abstract base class for a MAVROS sensor subscriber.

    Subclasses should define TOPIC and msg_type and implement `subscribe_callback`.
    The base class creates the ROS subscription and stores the latest received
    message in `self.data`.
    """
    TOPIC: str
    msg_type: type

    def __init__(self, drone_name: str, node: Node) -> None:
        """Create subscriber and initialize internal state.

        Args:
            drone_name: Topic namespace / prefix for the drone (e.g. '/drone1').
            node: rclpy Node used to create subscriptions and logging.
        """
        self.node = node
        self.drone_name = drone_name
        self.data: Optional[object] = None
        self.logger = self.node.get_logger()

        # Create subscriber with standardized QoS
        self.subscription = node.create_subscription(
            self.msg_type,
            self.drone_name + self.TOPIC,
            self.subscribe_callback,
            sensor_qos
        )
        self.logger.info(f'Subscribed to {self.drone_name + self.TOPIC}')

    @abstractmethod
    def subscribe_callback(self, data) -> None:
        """Callback invoked on incoming messages for the subscribed topic.

        Subclasses must implement this to accept the incoming message and
        update internal state accordingly.
        """
        raise NotImplementedError


class LocalPositionSensor(MavrosSensor):
    """Subscriber for local position (PoseStamped)."""

    TOPIC = '/mavros/local_position/pose'
    msg_type = PoseStamped

    def __init__(self, drone_name: str, node: Node) -> None:
        """Initialize local position subscriber."""
        super().__init__(drone_name=drone_name, node=node)

    def get_position(self) -> Vector3:
        """Return the current position (geometry_msgs/Vector3).

        Returns:
            geometry_msgs.msg.Vector3: position (x, y, z) in meters.
        """
        return self.data.pose.position

    def get_orientation(self) -> Quaternion:
        """Return the current orientation as quaternion.

        Returns:
            geometry_msgs.msg.Quaternion: orientation (x, y, z, w).
        """
        return self.data.pose.orientation

    def print_full_info(self) -> None:
        """Log a readable dump of local position information."""
        self.logger.info('-' * 50)
        self.logger.info('LOCAL POSITION DATA')
        self.logger.info(str(self))
        self.logger.info('-' * 50)

    def __str__(self) -> str:
        """Return a human-readable string representation of the latest pose."""
        position = self.get_position()
        orientation = self.get_orientation()
        return (
            f'Position: x={position.x:.2f}, y={position.y:.2f}, z={position.z:.2f}\n'
            f'Orientation: x={orientation.x:.2f}, y={orientation.y:.2f}, '
            f'z={orientation.z:.2f}, w={orientation.w:.2f}'
        )

    def subscribe_callback(self, data: PoseStamped) -> None:
        """Store incoming PoseStamped message."""
        self.data = data
        # self.print_full_info()


class IMU_Sensor(MavrosSensor):
    """Subscriber for IMU data (sensor_msgs/Imu)."""

    TOPIC = '/mavros/imu/data'
    msg_type = Imu

    def __init__(self, drone_name: str, node: Node) -> None:
        """Initialize IMU subscriber."""
        super().__init__(drone_name=drone_name, node=node)

    def get_time(self) -> Time:
        """Return the timestamp from the IMU message header."""
        return self.data.header.stamp

    def get_time_readable(self, timezone_offset: int = 3) -> str:
        """Return a human-readable local time string for the IMU timestamp.

        Args:
            timezone_offset: Offset from UTC in hours (e.g. 3 for UTC+3).

        Returns:
            str: Formatted local time string with timezone info.
        """
        unix_time = self.data.header.stamp.sec
        utc_time = datetime.fromtimestamp(unix_time)
        time_zone_offset = pytz.FixedOffset(offset=timezone_offset * 60)  # minutes
        local_time = utc_time.replace(tzinfo=pytz.utc).astimezone(tz=time_zone_offset)
        return local_time.strftime('%H:%M:%S %d:%m:%Y') + f' (UTC{timezone_offset:+03d})'

    def get_linear_acceleration(self) -> Vector3:
        """Return linear acceleration (m/s^2)."""
        return self.data.linear_acceleration

    def get_angular_velocity(self) -> Vector3:
        """Return angular velocity (rad/s)."""
        return self.data.angular_velocity

    def get_orientation(self) -> Quaternion:
        """Return orientation quaternion."""
        return self.data.orientation

    def get_yaw_NED(self) -> float:
        """Return yaw in degrees in the NED convention.

        NED: 0° = North, 90° = East.
        """
        yaw_deg = self.get_yaw_ENU()
        yaw_ned = (90 - yaw_deg) % 360
        return yaw_ned

    def get_yaw_ENU(self) -> float:
        """Return yaw in degrees in the ENU convention.

        ENU: 0° = East, 90° = North. Result is in range [0, 360).
        """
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
        """Return pitch in degrees (rotation around Y axis)."""
        orientation = self.get_orientation()
        x, y, z, w = orientation.x, orientation.y, orientation.z, orientation.w
        sinp = 2.0 * (w * y - z * x)
        if abs(sinp) >= 1:
            pitch_rad = math.copysign(math.pi / 2, sinp)
        else:
            pitch_rad = math.asin(sinp)
        return math.degrees(pitch_rad)

    def get_roll(self) -> float:
        """Return roll in degrees (rotation around X axis)."""
        orientation = self.get_orientation()
        x, y, z, w = orientation.x, orientation.y, orientation.z, orientation.w
        sinr_cosp = 2.0 * (w * x + y * z)
        cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
        roll_rad = math.atan2(sinr_cosp, cosr_cosp)
        return math.degrees(roll_rad)

    def print_full_info(self) -> None:
        """Log a readable dump of IMU information."""
        self.logger.info('-' * 50)
        self.logger.info('IMU DATA')
        self.logger.info(str(self))
        self.logger.info('-' * 50)

    def __str__(self) -> str:
        """Return a human-readable string representation of the latest IMU data."""
        time_readable = self.get_time_readable()
        linear_acceleration = self.get_linear_acceleration()
        angular_velocity = self.get_angular_velocity()
        orientation = self.get_orientation()
        return (
            f'Time: {time_readable}\n'
            f'Linear Acceleration: {linear_acceleration.x:.2f}, {linear_acceleration.y:.2f}, {linear_acceleration.z:.2f}\n'
            f'Angular Velocity: {angular_velocity.x:.2f}, {angular_velocity.y:.2f}, {angular_velocity.z:.2f}\n'
            f'Orientation: {orientation.x:.2f}, {orientation.y:.2f}, {orientation.z:.2f}, {orientation.w:.2f}\n'
            f'Quaternion course: {self.get_yaw_NED():.2f}°'
        )
    
    def subscribe_callback(self, data: Imu) -> None:
        """Store incoming IMU message."""
        self.data = data
        # self.print_full_info()


class Magnetometer(MavrosSensor):
    """Subscriber for magnetometer (sensor_msgs/MagneticField)."""

    TOPIC = '/mavros/imu/mag'
    msg_type = MagneticField

    def __init__(self, drone_name: str, node: Node) -> None:
        """Initialize magnetometer subscriber."""
        super().__init__(drone_name=drone_name, node=node)

    def get_magnetic_field(self) -> Vector3:
        """Return magnetic field vector (Tesla)."""
        return self.data.magnetic_field

    def get_heading(self) -> float:
        """Return heading in degrees (0° = north)."""
        mag_field = self.get_magnetic_field()
        heading_rad = math.atan2(mag_field.y, mag_field.x)
        heading_deg = math.degrees(heading_rad)
        if heading_deg < 0:
            heading_deg += 360
        return heading_deg

    def print_full_info(self) -> None:
        """Log a readable dump of magnetometer information."""
        self.logger.info('-' * 50)
        self.logger.info('MAGNETOMETER DATA')
        self.logger.info(str(self))
        self.logger.info('-' * 50)

    def __str__(self) -> str:
        """Return a human-readable string representation of the latest magnetometer data."""
        mag_field = self.get_magnetic_field()
        heading = self.get_heading()
        return (
            f'Magnetic Field: {mag_field.x:.2f}, {mag_field.y:.2f}, {mag_field.z:.2f}\n'
            f'Heading: {heading:.2f}°'
        )

    def subscribe_callback(self, data: MagneticField) -> None:
        """Store incoming MagneticField message."""
        self.data = data
        # self.print_full_info()


class Barometer(MavrosSensor):
    """Subscriber for barometer/altitude (mavros_msgs/Altitude)."""

    TOPIC = '/mavros/altitude'
    msg_type = Altitude

    def __init__(self, drone_name: str, node: Node) -> None:
        """Initialize barometer subscriber."""
        super().__init__(drone_name=drone_name, node=node)

    def get_relative_altitude(self) -> float:
        """Return relative altitude in meters."""
        return self.data.relative

    def get_asml_altitude(self) -> float:
        """Return altitude above mean sea level in meters."""
        return self.data.amsl

    def print_full_info(self) -> None:
        """Log a readable dump of barometer information."""
        self.logger.info('-' * 50)
        self.logger.info('BAROMETER DATA')
        self.logger.info(str(self))
        self.logger.info('-' * 50)

    def __str__(self) -> str:
        """Return a human-readable string representation of the latest altitude data."""
        relative_altitude = self.get_relative_altitude()
        absolute_altitude = self.get_asml_altitude()
        return (
            f'Relative Altitude: {relative_altitude:.2f} m\n'
            f'Absolute Altitude: {absolute_altitude:.2f} m'
        )

    def subscribe_callback(self, data: Altitude) -> None:
        """Store incoming Altitude message."""
        self.data = data
        # self.print_full_info()


class GPS_Sensor(MavrosSensor):
    """Subscriber for global position (sensor_msgs/NavSatFix)."""

    TOPIC = '/mavros/global_position/global'
    msg_type = NavSatFix

    def __init__(self, drone_name: str, node: Node) -> None:
        """Initialize GPS subscriber."""
        super().__init__(drone_name=drone_name, node=node)

    def get_latitude(self) -> float:
        """Return current latitude in degrees."""
        return self.data.latitude

    def get_longitude(self) -> float:
        """Return current longitude in degrees."""
        return self.data.longitude

    def get_altitude(self) -> float:
        """Return current altitude in meters."""
        return self.data.altitude

    def print_full_info(self) -> None:
        """Log a readable dump of GPS information."""
        self.logger.info('-' * 50)
        self.logger.info('GPS DATA')
        self.logger.info(str(self))
        self.logger.info('-' * 50)

    def __str__(self) -> str:
        """Return a human-readable string representation of the latest GPS data."""
        latitude = self.get_latitude()
        longitude = self.get_longitude()
        altitude = self.get_altitude()
        return (
            f'Latitude: {latitude:.6f}\n'
            f'Longitude: {longitude:.6f}\n'
            f'Altitude: {altitude:.2f} m'
        )

    def subscribe_callback(self, data: NavSatFix) -> None:
        """Store incoming NavSatFix message."""
        self.data = data
        # self.print_full_info()

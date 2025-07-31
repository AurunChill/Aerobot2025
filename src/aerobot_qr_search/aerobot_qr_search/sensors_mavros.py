import math
import pytz
import struct
from datetime import datetime
from abc import ABC, abstractmethod

import cv2
import numpy as np
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from mavros_msgs.msg import Altitude
from sensor_msgs.msg import Imu, MagneticField, NavSatFix, LaserScan, Image, PointCloud2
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
               f'Quaternion cource: {self.get_yaw():.2f}°'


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


class Lidar(MavrosSensor):
    TOPIC = '/scan'
    msg_type = LaserScan

    def __init__(self, drone_name: str, node: Node):
        super().__init__(drone_name=drone_name, node=node)

    def get_angle_min(self) -> float:
        """Returns minimum angle in radians"""
        return self.data.angle_min
    
    def get_angle_max(self) -> float:
        """Returns maximum angle in radians"""
        return self.data.angle_max
    
    def get_angles(self) -> list[float]:
        """Returns angles for each range measurement"""
        return [self.data.angle_min + i * self.data.angle_increment 
                for i in range(len(self.data.ranges))]
    
    def get_scan_time(self) -> float:
        """Returns scan time in seconds"""
        return self.data.scan_time
    
    def get_range_min(self) -> float:
        """Returns minimum range in meters"""
        return self.data.range_min
    
    def get_range_max(self) -> float:
        """Returns maximum range in meters"""
        return self.data.range_max

    def get_ranges(self) -> list[float]:
        """Returns lidar ranges in meters"""
        return self.data.ranges
    
    def get_cartesian_points(self) -> list[tuple[float, float]]:
        """
        Converts polar scan (range, angle) to Cartesian (x, y) coordinates
        in the LiDAR frame.
        """
        points = []
        for r, theta in zip(self.data.ranges, self.get_angles()):
            if math.isfinite(r):
                x = r * math.cos(theta)
                y = r * math.sin(theta)
                points.append((x, y))
        return points
    
    def print_full_info(self):
        """Prints full lidar data"""
        self.logger.info('-' * 50)
        self.logger.info('LIDAR DATA')
        self.logger.info(str(self))
        self.logger.info('-' * 50)

    def visualize(self, plot_type='cartesian'):
        """
        Visualizes lidar data in real time
        plot_type: 'cartesian' or 'polar'
        """
        if not hasattr(self, 'fig'):
            # Initialize plot on first call
            plt.ion()  # Enable interactive mode
            if plot_type == 'polar':
                self.fig, self.ax = plt.subplots(subplot_kw=dict(projection='polar'), figsize=(8, 8))
            else:
                self.fig, self.ax = plt.subplots(figsize=(8, 8))
            self.plot_type = plot_type
        # Clear previous data
        self.ax.clear()
        if self.plot_type == 'polar':
            angles = self.get_angles()
            ranges = self.get_ranges()
            # Filter out infinite values
            valid_data = [(a, r) for a, r in zip(angles, ranges) if math.isfinite(r)]
            if valid_data:
                angles_valid, ranges_valid = zip(*valid_data)
                self.ax.scatter(angles_valid, ranges_valid, c='red', s=1)
            self.ax.set_ylim(0, self.get_range_max())
            self.ax.set_title('LiDAR Scan (Polar View)')
        else:  # cartesian
            points = self.get_cartesian_points()
            if points:
                x_coords, y_coords = zip(*points)
                self.ax.scatter(x_coords, y_coords, c='red', s=1)
                range_max = self.get_range_max()
                self.ax.set_xlim(-range_max, range_max)
                self.ax.set_ylim(-range_max, range_max)
                self.ax.set_aspect('equal')
                self.ax.grid(True)
                self.ax.set_xlabel('X (meters)')
                self.ax.set_ylabel('Y (meters)')
                self.ax.set_title('LiDAR Scan (Cartesian View)')
        plt.pause(0.01)  # Small pause to allow GUI update

    def __str__(self) -> str:
        """Returns lidar data in readable format"""
        angle_min = self.get_angle_min()
        angle_max = self.get_angle_max()
        scan_time = self.get_scan_time()
        range_min = self.get_range_min()
        range_max = self.get_range_max()
        ranges = self.get_ranges()
        return f'Angle Min: {angle_min:.2f}\n' \
               f'Angle Max: {angle_max:.2f}\n' \
               f'Scan Time: {scan_time:.2f}\n' \
               f'Range Min: {range_min:.2f}\n' \
               f'Range Max: {range_max:.2f}'
    
    def subscribe_callback(self, data: LaserScan):
        self.data = data
        # self.visualize()
        # self.print_full_info()

class Camera(MavrosSensor):
    TOPIC = '/camera'
    msg_type = Image

    def __init__(self, drone_name: str, node: Node):
        super().__init__(drone_name, node)
        self.bridge = CvBridge()

    def get_width(self) -> int:
        """Returns image width in pixels"""
        return self.data.width
    
    def get_height(self) -> int:
        """Returns image height in pixels"""
        return self.data.height
    
    def get_encoding(self) -> str:
        """Returns image encoding (e.g., 'bgr8', 'rgb8', 'mono8')"""
        return self.data.encoding
    
    def get_step(self) -> int:
        """Returns full row length in bytes"""
        return self.data.step
    
    def get_image_data(self) -> bytes:
        """Returns raw image data as bytes"""
        return self.data.data
    
    def get_cv_image(self) -> np.ndarray:
        """Converts ROS Image to OpenCV format"""
        try:
            cv_image = self.bridge.imgmsg_to_cv2(self.data, "bgr8")
            return cv_image
        except Exception as e:
            self.logger.info(f"Error converting image: {e}")
            return None
    
    def visualize(self, window_name: str = 'Camera Feed', size: tuple = (320, 240)):
        """Visualizes camera feed in real time"""
        cv_image = self.get_cv_image()
        if cv_image is not None:
            resized_image = cv2.resize(cv_image, size)
            cv2.imshow(window_name, resized_image)
            cv2.waitKey(1)  # Non-blocking wait
    
    def print_full_info(self):
        """Prints full camera data"""
        self.logger.info('-' * 50)
        self.logger.info('CAMERA DATA')
        self.logger.info(str(self))
        self.logger.info('-' * 50)
    
    def __str__(self) -> str:
        """Returns camera data in readable format"""
        return f'Width: {self.get_width()}px\n' \
               f'Height: {self.get_height()}px\n' \
               f'Encoding: {self.get_encoding()}\n' \
               f'Step: {self.get_step()} bytes'
    
    def subscribe_callback(self, data: Image):
        self.data = data
        # self.visualize()
        # self.print_full_info()


class CameraDown(Camera):
    TOPIC = '/camera_down'
    def subscribe_callback(self, data):
        self.data = data
        # self.visualize(window_name='Camera Down Feed')
        # self.print_full_info()


class DepthCamera(MavrosSensor):
    TOPIC = '/depth_camera'
    msg_type = Image
    def __init__(self, drone_name: str, node: Node):
        super().__init__(drone_name, node)
        self.bridge = CvBridge()

    def get_width(self) -> int:
        """Returns depth image width in pixels"""
        return self.data.width
    
    def get_height(self) -> int:
        """Returns depth image height in pixels"""
        return self.data.height
    
    def get_encoding(self) -> str:
        """Returns depth encoding (usually '32FC1' or '16UC1')"""
        return self.data.encoding
    
    def get_depth_image(self) -> np.ndarray:
        """Converts ROS depth image to numpy array"""
        try:
            if self.data.encoding == "32FC1":
                depth_image = self.bridge.imgmsg_to_cv2(self.data, "32FC1")
            elif self.data.encoding == "16UC1":
                depth_image = self.bridge.imgmsg_to_cv2(self.data, "16UC1")
                depth_image = depth_image.astype(np.float32) / 1000.0  # Convert to meters
            else:
                depth_image = self.bridge.imgmsg_to_cv2(self.data, "passthrough")
            return depth_image
        except Exception as e:
            self.logger.info(f"Error converting depth image: {e}")
            return None
    
    def get_max_depth(self) -> float:
        """Returns maximum depth value in meters"""
        depth_img = self.get_depth_image()
        if depth_img is not None:
            valid_depths = depth_img[np.isfinite(depth_img) & (depth_img > 0)]
            return np.max(valid_depths) if len(valid_depths) > 0 else 0.0
        return 0.0
    
    def get_min_depth(self) -> float:
        """Returns minimum depth value in meters"""
        depth_img = self.get_depth_image()
        if depth_img is not None:
            valid_depths = depth_img[np.isfinite(depth_img) & (depth_img > 0)]
            return np.min(valid_depths) if len(valid_depths) > 0 else 0.0
        return 0.0
    
    def visualize(self):
        """Visualizes depth camera data"""
        depth_image = self.get_depth_image()
        if depth_image is not None:
            # Remove NaN and inf values
            valid_mask = np.isfinite(depth_image) & (depth_image > 0)
            if np.any(valid_mask):
                # Copy image for processing
                depth_clean = depth_image.copy()
                
                depth_clean[~valid_mask] = 0
                # Find min/max only for valid values
                valid_depths = depth_image[valid_mask]
                min_depth = np.min(valid_depths)
                max_depth = np.max(valid_depths)
                self.logger.info(f"Depth range: {min_depth:.2f}m - {max_depth:.2f}m")
                # Normalize only valid values
                if max_depth > min_depth:
                    # Scale to 0-255 range
                    depth_normalized = np.zeros_like(depth_clean, dtype=np.uint8)
                    depth_normalized[valid_mask] = ((depth_clean[valid_mask] - min_depth) / 
                                                (max_depth - min_depth) * 255).astype(np.uint8)
                else:
                    depth_normalized = np.zeros_like(depth_clean, dtype=np.uint8)
                # Apply color map
                depth_colormap = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)
                # Make invalid areas black
                depth_colormap[~valid_mask] = [0, 0, 0]
                cv2.imshow('Depth Camera', depth_colormap)
            else:
                # If no valid data - show black image
                black_image = np.zeros((depth_image.shape[0], depth_image.shape[1], 3), dtype=np.uint8)
                cv2.putText(black_image, "No valid depth data", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                cv2.imshow('Depth Camera', black_image)
                self.logger.info("No valid depth data received")
            cv2.waitKey(1)
    
    def print_full_info(self):
        """Prints full depth camera data"""
        self.logger.info('-' * 50)
        self.logger.info('DEPTH CAMERA DATA')
        self.logger.info(str(self))
        self.logger.info('-' * 50)
    
    def __str__(self) -> str:
        """Returns depth camera data in readable format"""
        min_depth = self.get_min_depth()
        max_depth = self.get_max_depth()
        return f'Width: {self.get_width()}px\n' \
               f'Height: {self.get_height()}px\n' \
               f'Encoding: {self.get_encoding()}\n' \
               f'Min Depth: {min_depth:.2f}m\n' \
               f'Max Depth: {max_depth:.2f}m'
    
    def subscribe_callback(self, data: Image):
        self.data = data
        # self.visualize()
        # self.print_full_info()


class DepthCloud(MavrosSensor):
    TOPIC = '/depth/cloud'
    msg_type = PointCloud2

    def __init__(self, drone_name: str, node: Node):
        super().__init__(drone_name, node)

    def get_width(self) -> int:
        """Returns point cloud width"""
        return self.data.width
    
    def get_height(self) -> int:
        """Returns point cloud height"""
        return self.data.height
    
    def get_point_step(self) -> int:
        """Returns length of a point in bytes"""
        return self.data.point_step
    
    def get_row_step(self) -> int:
        """Returns length of a row in bytes"""
        return self.data.row_step
    
    def is_dense(self) -> bool:
        """Returns True if there are no invalid points"""
        return self.data.is_dense
    
    def get_points(self) -> list:
        """Returns list of points as (x, y, z) tuples"""
        points = []
        # Manual parsing of point cloud data
        point_step = self.data.point_step
        for i in range(0, len(self.data.data), point_step):
            # Assume XYZ are first 12 bytes (3 floats)
            if i + 12 <= len(self.data.data):
                x, y, z = struct.unpack('fff', self.data.data[i:i+12])
                if not (math.isnan(x) or math.isnan(y) or math.isnan(z)):
                    points.append((x, y, z))
        return points
    
    def get_colored_points(self) -> list:
        """Returns list of points with RGB as (x, y, z, r, g, b) tuples"""
        points = []
        point_step = self.data.point_step
        
        # Try to find RGB field offset
        rgb_offset = 12  # Usually after XYZ (3 * 4 bytes)
        
        for i in range(0, len(self.data.data), point_step):
            if i + rgb_offset + 4 <= len(self.data.data):
                x, y, z = struct.unpack('fff', self.data.data[i:i+12])
                if not (math.isnan(x) or math.isnan(y) or math.isnan(z)):
                    try:
                        # Try to extract RGB
                        rgb_packed = struct.unpack('I', self.data.data[i+rgb_offset:i+rgb_offset+4])[0]
                        r = (rgb_packed >> 16) & 0xff
                        g = (rgb_packed >> 8) & 0xff
                        b = rgb_packed & 0xff
                        points.append((x, y, z, r, g, b))
                    except:
                        # Fallback to white color
                        points.append((x, y, z, 255, 255, 255))
        return points
    
    def visualize(self, view='3d'):
        """
        Visualizes point cloud
        view: '3d' for 3D scatter plot, 'top' for top-down view
        """
        if not hasattr(self, 'fig'):
            plt.ion()
            if view == '3d':
                from mpl_toolkits.mplot3d import Axes3D
                self.fig = plt.figure(figsize=(10, 8))
                self.ax = self.fig.add_subplot(111, projection='3d')
            else:
                self.fig, self.ax = plt.subplots(figsize=(8, 8))
            self.view_type = view
        
        self.ax.clear()
        points = self.get_points()
        
        if points:
            x_coords, y_coords, z_coords = zip(*points)
            
            if self.view_type == '3d':
                self.ax.scatter(x_coords, y_coords, z_coords, c=z_coords, 
                               cmap='viridis', s=1)
                self.ax.set_xlabel('X (meters)')
                self.ax.set_ylabel('Y (meters)')
                self.ax.set_zlabel('Z (meters)')
                self.ax.set_title('3D Point Cloud')
            else:  # top view
                self.ax.scatter(x_coords, y_coords, c=z_coords, 
                               cmap='viridis', s=1)
                self.ax.set_xlabel('X (meters)')
                self.ax.set_ylabel('Y (meters)')
                self.ax.set_title('Point Cloud (Top View)')
                self.ax.set_aspect('equal')
        
        plt.pause(0.01)
    
    def print_full_info(self):
        """Prints full point cloud data"""
        self.logger.info('-' * 50)
        self.logger.info('DEPTH CLOUD DATA')
        self.logger.info(str(self))
        self.logger.info('-' * 50)
    
    def __str__(self) -> str:
        """Returns point cloud data in readable format"""
        points = self.get_points()
        num_points = len(points)
        return f'Width: {self.get_width()}\n' \
               f'Height: {self.get_height()}\n' \
               f'Point Step: {self.get_point_step()} bytes\n' \
               f'Row Step: {self.get_row_step()} bytes\n' \
               f'Is Dense: {self.is_dense()}\n' \
               f'Number of Points: {num_points}'
    
    def subscribe_callback(self, data: PointCloud2):
        self.data = data
        # self.visualize()
        # self.print_full_info()
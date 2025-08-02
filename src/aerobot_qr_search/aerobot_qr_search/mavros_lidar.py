import math

import matplotlib.pyplot as plt
from rclpy.node import Node
from sensor_msgs.msg import LaserScan

from aerobot_qr_search.mavros_sensors import MavrosSensor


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
        Converts polar scan (range, angle) to Cartesian (x, y) coordinates in the LiDAR frame.
        """
        return [(r * math.cos(theta), r * math.sin(theta)) for r, theta in zip(self.get_ranges(), self.get_angles())]
    
    def convert_to_cartesian(self, scan: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """Converts polar scan (range, angle) to Cartesian (x, y) coordinates"""
        return [(r * math.cos(theta), r * math.sin(theta)) for r, theta in scan]
    
    def filter_by_degree(self, degree: int) -> list[tuple[float, float]]:
        """Filters lidar scan by angle in degrees"""
        result = []
        cur_int_deg = None
        data = list(zip(self.get_ranges(), self.get_angles()))
        for range, angle in data:
            int_deg = int(math.degrees(angle))
            if int_deg % degree == 0 and int_deg != cur_int_deg:
                result.append((range, angle))
                cur_int_deg = int(angle)
        return result
    
    def print_full_info(self):
        """Prints full lidar data"""
        self.logger.info('-' * 50)
        self.logger.info('LIDAR DATA')
        self.logger.info(str(self))
        self.logger.info('-' * 50)

    def visualize(self, plot_type='cartesian', angles: list[float] | None = None, ranges: list[float] | None = None):
        """
        Visualizes lidar data in real time
        plot_type: 'cartesian' or 'polar'
        """
        if angles is None:
            angles = self.get_angles()
        if ranges is None:
            ranges = self.get_ranges()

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
        filter_data = self.filter_by_degree(degree=2)
        ranges, angles = zip(*filter_data)
        print([round(range, 2) for range in ranges])
        print([round(angle, 2) for angle in angles])
        # coortenated_data = self.convert_to_cartesian(scan=filter_data)
        # ranges, angles = zip(*coortenated_data)
        # self.visualize(ranges=ranges, angles=angles)
        # self.print_full_info()

import queue
import time
import struct
import math
from threading import Thread

import cv2
import numpy as np
import matplotlib.pyplot as plt
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, PointCloud2
from rclpy.node import Node

from aerobot_qr_search.mavros_sensors import MavrosSensor


_gui_thread = None
_gui_running = False
_image_queue = queue.Queue()


def _global_gui_loop():
    """Global GUI loop for camera visualization in separate thread"""
    while _gui_running:
        try:
            # Получаем все изображения из очереди
            while not _image_queue.empty():
                window_name, image = _image_queue.get_nowait()
                cv2.imshow(window_name, image)
            
            cv2.waitKey(1)  # Только один waitKey для всех окон
            time.sleep(0.01)
        except queue.Empty:
            time.sleep(0.01)
        except Exception as e:
            time.sleep(0.01)


class CameraQR(MavrosSensor):
    TOPIC = '/camera'
    msg_type = Image

    def __init__(self, drone_name: str, node: Node):
        super().__init__(drone_name, node)
        self.bridge = CvBridge()
        self.thread = None
        self.visualizing = False
        self.detector = ()
        self.qr_detector = cv2.QRCodeDetector()
        self.last_qr_data: tuple[str, list[list[int, int]]] = None
        self.last_qr_time = 0.0  # Timestamp of last QR detection
        self.qr_data_timeout = 3.0  # QR data expires after 3 seconds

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
        
    def detect_qr(self, cv_image: np.ndarray) -> tuple[str, list[list[int, int]]]:
        """Detects QR code in an image"""
        try:
            data, points, _ = self.qr_detector.detectAndDecode(cv_image)
            return data, points
        except Exception as e:
            self.logger.info(f"Error detecting QR code: {e}")
            return '', None

    def clear_qr_data(self):
        """Clear stored QR data"""
        self.last_qr_data = None
        self.last_qr_time = 0.0

    def is_qr_data_fresh(self) -> bool:
        """Check if QR data is fresh (not expired)"""
        if self.last_qr_data is None:
            return False
        return (time.time() - self.last_qr_time) < self.qr_data_timeout

    def get_fresh_qr_data(self) -> tuple[str, list[list[int, int]]]:
        """Get QR data only if it's fresh"""
        if self.is_qr_data_fresh():
            return self.last_qr_data
        return None

    def start_camera_visualization(self, window_name: str = 'Camera Feed', size: tuple = (320, 240)):
        """Start camera visualization in separate thread"""
        global _gui_thread, _gui_running
        if not _gui_running:
            _gui_running = True
            _gui_thread = Thread(target=_global_gui_loop, daemon=True)
            _gui_thread.start()
        # Запускаем свой поток для подготовки изображений
        self.visualizing = True
        self.camera_thread = Thread(target=self._camera_loop, args=(window_name, size), daemon=True)
        self.camera_thread.start()

    def stop_camera_visualization(self):
        """Stop camera visualization"""
        self.visualizing = False
        cv2.destroyAllWindows()
        self.logger.info("Camera visualization stopped")

    def _camera_loop(self, window_name: str, size: tuple):
        """Camera visualization loop"""
        while self.visualizing:
            try:
                cv_image = self.get_cv_image()
                if cv_image is not None:
                    # Show fresh QR data only
                    if self.is_qr_data_fresh():
                        data, points = self.last_qr_data
                        # Draw QR code
                        if data and points is not None:
                            points = np.array(points, dtype=np.int32)
                            cv2.polylines(cv_image, [points], True, (0, 255, 0), 3)
                            # Find text position
                            if len(points) > 0 and len(points[0]) > 0:
                                text_pos = (points[0][0][0], points[0][0][1] - 10)
                            else:
                                text_pos = (10, 30)
                            cv2.putText(cv_image, data, text_pos, 
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    
                    # Add timestamp info
                    cv2.putText(cv_image, f"QR Fresh: {self.is_qr_data_fresh()}", 
                               (10, cv_image.shape[0] - 20), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    
                    resized_image = cv2.resize(cv_image, size)
                    _image_queue.put((window_name, resized_image))
                time.sleep(0.1)
            except Exception as e:
                self.logger.error(f"Camera loop error: {e}")
                time.sleep(0.1)

    def print_full_info(self):
        """Prints full camera data"""
        self.logger.info('-' * 50)
        self.logger.info('CAMERA DATA')
        self.logger.info(str(self))
        self.logger.info('-' * 50)
    
    def __str__(self) -> str:
        """Returns camera data in readable format"""
        qr_value = self.last_qr_data[0] if self.last_qr_data else 'None'
        fresh_status = "Fresh" if self.is_qr_data_fresh() else "Expired"
        return f'Width: {self.get_width()}px\n' \
               f'Height: {self.get_height()}px\n' \
               f'Encoding: {self.get_encoding()}\n' \
               f'Step: {self.get_step()} bytes\n' \
               f'Last QR Val: {qr_value} ({fresh_status})'
    
    def subscribe_callback(self, data: Image):
        self.data = data
        detection = self.detect_qr(self.get_cv_image())
        if detection[0] != '':
            self.last_qr_data = detection
            self.last_qr_time = time.time()
            # self.logger.info(f"QR detected: {detection[0]}")
        # self.visualize()
        # self.print_full_info()


class CameraQRDown(CameraQR):
    TOPIC = '/camera_down'
    def subscribe_callback(self, data):
        self.data = data
        detection = self.detect_qr(self.get_cv_image())
        if detection[0] != '':
            self.last_qr_data = detection
            self.last_qr_time = time.time()
            # self.logger.info(f"QR Down detected: {detection[0]}")
        # self.visualize(window_name='Camera Down Feed')
        # self.print_full_info()


# Остальные классы остаются без изменений...
class DepthCamera(MavrosSensor):
    TOPIC = '/depth_camera'
    msg_type = Image
    def __init__(self, drone_name: str, node: Node):
        super().__init__(drone_name, node)
        self.bridge = CvBridge()
        self.thread = None
        self.visualizing = False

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
    
    def start_visualization(self, window_name: str = 'Depth Camera Feed', size: tuple = (320, 240)):
        """Start depth camera visualization in separate thread"""
        if not self.visualizing:
            self.visualizing = True
            self.thread = Thread(target=self._camera_loop, args=(window_name, size), daemon=True)
            self.thread.start()
            self.logger.info("Depth camera visualization started")

    def stop_visualization(self):
        """Stop depth camera visualization"""
        self.visualizing = False
        cv2.destroyAllWindows()
        self.logger.info("Depth camera visualization stopped")

    def _camera_loop(self):
        """Depth camera visualization loop running in separate thread"""
        while self.visualizing:
            try:
                self._visualize()
            except Exception as e:
                self.logger.debug(f"Depth camera visualization error: {e}")
    
    def _visualize(self):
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
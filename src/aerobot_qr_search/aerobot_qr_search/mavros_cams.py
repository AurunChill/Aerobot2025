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

try:
    from pyzbar.pyzbar import decode as zbar_decode
    HAS_PYZBAR = True
except ImportError:
    HAS_PYZBAR = False
    print("Warning: pyzbar not available. Using OpenCV only.")

_gui_thread = None
_gui_running = False
_image_queue = queue.Queue()


def _global_gui_loop():
    """ Global GUI loop """
    while _gui_running:
        try:
            window_name, frame = _image_queue.get(timeout=1)
            cv2.imshow(window_name, frame)
            if cv2.waitKey(1) == 27:
                break
        except:
            continue


class CameraQR(MavrosSensor):
    TOPIC = '/camera'
    msg_type = Image

    def __init__(self, drone_name: str, node: Node):
        super().__init__(drone_name, node)
        self.bridge = CvBridge()
        self.thread = None
        self.visualizing = False
        self.qr_detector = cv2.QRCodeDetector()
        
        # Store single and multiple detections separately
        self.last_qr_data: tuple[str, list[list[int, int]]] = None  # For backward compatibility
        self.last_detections: list[tuple[str, np.ndarray, tuple[float, float]]] = []  # All detections
        
        # Enhanced detection flags
        self.enhance_search = False
        self.multidetect = False
        
        # Camera parameters (will be calculated from image)
        self.hfov = 69.0  # Default horizontal FOV in degrees
        self.vfov = 42.0  # Default vertical FOV in degrees
        
        # Detection buffer for multidetect
        self.detection_buffer = []
        self.buffer_size = 3
        self.last_detection_time = 0
        self.detection_interval = 0.1

    def calculate_fov(self):
        """Calculate FOV based on image dimensions"""
        if hasattr(self, 'data') and self.data:
            width = self.get_width()
            height = self.get_height()
            # Assuming standard camera sensor
            # For typical drone camera with 4:3 aspect ratio
            aspect_ratio = width / height
            if aspect_ratio > 1.4:  # 16:9 or similar
                self.hfov = 100.0
                self.vfov = 67.7
            else:  # 4:3 or similar
                self.hfov = 69.0
                self.vfov = 42.0
            self.logger.debug(f"Camera FOV calculated: HFOV={self.hfov}°, VFOV={self.vfov}°")

    def get_width(self) -> int:
        """Returns image width in pixels"""
        return self.data.width if hasattr(self, 'data') and self.data else 640
    
    def get_height(self) -> int:
        """Returns image height in pixels"""
        return self.data.height if hasattr(self, 'data') and self.data else 480
    
    def get_encoding(self) -> str:
        """Returns image encoding (e.g., 'bgr8', 'rgb8', 'mono8')"""
        return self.data.encoding if hasattr(self, 'data') and self.data else 'bgr8'
    
    def get_step(self) -> int:
        """Returns full row length in bytes"""
        return self.data.step if hasattr(self, 'data') and self.data else 0
    
    def get_image_data(self) -> bytes:
        """Returns raw image data as bytes"""
        return self.data.data if hasattr(self, 'data') and self.data else b''
    
    def get_cv_image(self) -> np.ndarray:
        """Converts ROS Image to OpenCV format"""
        try:
            cv_image = self.bridge.imgmsg_to_cv2(self.data, "bgr8")
            return cv_image
        except Exception as e:
            self.logger.debug(f"Error converting image: {e}")
            return None
    
    def apply_fast_gamma(self, img):
        """Apply fast gamma correction for better QR detection"""
        table = np.array([min(255, int((i / 255.0) ** 0.5 * 255)) for i in range(256)]).astype("uint8")
        return cv2.LUT(img, table)
    
    def detect_qr_pyzbar(self, img):
        """Detect QR using pyzbar - returns list of detections"""
        if not HAS_PYZBAR:
            return []
        detections = []
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        try:
            decoded = zbar_decode(gray)
            for obj in decoded:
                pts = []
                if hasattr(obj, 'polygon') and obj.polygon:
                    pts = [[p.x, p.y] for p in obj.polygon]
                else:
                    r = obj.rect
                    pts = [[r.left, r.top], 
                          [r.left + r.width, r.top],
                          [r.left + r.width, r.top + r.height],
                          [r.left, r.top + r.height]]
                data = obj.data.decode('utf-8') if obj.data else ''
                if data:
                    detections.append((data, np.array(pts)))
        except:
            pass
        return detections
    
    def detect_qr_opencv(self, img):
        """Detect QR using OpenCV - returns list of detections"""
        detections = []
        try:
            # Try detectAndDecodeMulti if multidetect is enabled
            if self.multidetect and hasattr(self.qr_detector, 'detectAndDecodeMulti'):
                success, decoded_info, points, _ = self.qr_detector.detectAndDecodeMulti(img)
                if success and decoded_info:
                    for i, data in enumerate(decoded_info):
                        if data and points is not None and i < len(points):
                            detections.append((data, points[i].reshape(-1, 2)))
            else:
                # Single detection
                data, points, _ = self.qr_detector.detectAndDecode(img)
                if data and points is not None:
                    detections.append((data, points.reshape(-1, 2)))
        except:
            pass
        return detections
    
    def calculate_offset(self, pts: np.ndarray, img_width: int, img_height: int, height_m: float = 2.0) -> tuple[float, float]:
        """Calculate offset from image center to QR center in drone local coordinates"""
        img_cx, img_cy = img_width / 2.0, img_height / 2.0
        
        # Calculate center of QR code
        qr_cx = np.mean(pts[:, 0])
        qr_cy = np.mean(pts[:, 1])
        
        # Calculate offset from image center (in pixels)
        offset_x_px = qr_cx - img_cx
        offset_y_px = qr_cy - img_cy
        
        # Convert pixel offset to angular offset
        angle_x = (offset_x_px / (img_width/2)) * math.radians(self.hfov / 2)
        angle_y = (offset_y_px / (img_height/2)) * math.radians(self.vfov / 2)
        
        # Convert angular offset to lateral offset in CAMERA/DRONE LOCAL coordinates
        # Camera X axis points right, Y axis points down
        # Drone X axis points forward, Y axis points left
        local_forward = math.tan(angle_y) * height_m  # negative because camera Y is down
        local_right = math.tan(angle_x) * height_m
        
        return (local_forward, local_right)
    
    def detect_qr_enhanced(self, cv_image: np.ndarray) -> list[tuple[str, np.ndarray, tuple[float, float]]]:
        """
        Enhanced QR detection with multiple methods and offset calculation.
        Returns list of tuples: (data, points, (forward_offset, right_offset))
        """
        if cv_image is None:
            return []
        
        h, w = cv_image.shape[:2]
        all_detections = []
        seen_data = set()  # To avoid duplicates
        
        imgs_to_try = [cv_image]
        
        if self.enhance_search:
            # Fast gamma correction
            gamma_img = self.apply_fast_gamma(cv_image)
            imgs_to_try.append(gamma_img)
            
            # Also try with sharpening
            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
            sharp_img = cv2.filter2D(cv_image, -1, kernel)
            imgs_to_try.append(sharp_img)
        
        # Try detection on each image
        for img in imgs_to_try:
            # Try pyzbar first (usually more robust)
            if HAS_PYZBAR:
                detections = self.detect_qr_pyzbar(img)
                for data, pts in detections:
                    if data not in seen_data:
                        offset = self.calculate_offset(pts, w, h)
                        all_detections.append((data, pts, offset))
                        seen_data.add(data)
                        if not self.multidetect:
                            return all_detections  # Return immediately if not multidetect
            
            # Try OpenCV
            detections = self.detect_qr_opencv(img)
            for data, pts in detections:
                if data not in seen_data:
                    offset = self.calculate_offset(pts, w, h)
                    all_detections.append((data, pts, offset))
                    seen_data.add(data)
                    if not self.multidetect:
                        return all_detections  # Return immediately if not multidetect
        
        return all_detections
    
    def get_all_qr_codes(self) -> list[tuple[str, np.ndarray, tuple[float, float]]]:
        """
        Get all detected QR codes with their positions and offsets.
        Returns list of tuples: (data, points, (forward_offset, right_offset))
        """
        return self.last_detections.copy()
    
    def get_primary_qr(self) -> tuple[str, np.ndarray, tuple[float, float]]:
        """
        Get the primary (first/largest) QR code detection.
        Returns: (data, points, (forward_offset, right_offset)) or ('', None, None)
        """
        if self.last_detections:
            return self.last_detections[0]
        return '', None, None
    
    def get_qr_by_data(self, target_data: str) -> tuple[str, np.ndarray, tuple[float, float]]:
        """
        Get specific QR code by its data content.
        Returns: (data, points, (forward_offset, right_offset)) or ('', None, None)
        """
        if not self.last_detections:
            return '', None, None
        for data, pts, offset in self.last_detections:
            if data == target_data:
                return data, pts, offset
    
    def detect_qr(self, cv_image: np.ndarray, apply_filters: bool = False) -> tuple[str, list[list[int, int]]]:
        """
        Legacy detection method for backward compatibility.
        Returns only the first detection as (data, points_list)
        """
        if self.enhance_search or apply_filters:
            detections = self.detect_qr_enhanced(cv_image)
            if detections:
                data, pts, _ = detections[0]
                return data, pts.tolist() if pts is not None else None
            return '', None
        
        # Simple OpenCV detection
        try:
            if cv_image is None:
                return '', None
            data, points, _ = self.qr_detector.detectAndDecode(cv_image)
            return data, points.tolist() if points is not None else None
        except Exception as e:
            self.logger.debug(f"QR detection error: {e}")
            return '', None

    def start_camera_visualization(self, window_name: str = 'Camera Feed', size: tuple = (320, 240)):
        """Start camera visualization in separate thread"""
        global _gui_thread, _gui_running
        if not _gui_running:
            _gui_running = True
            _gui_thread = Thread(target=_global_gui_loop, daemon=True)
            _gui_thread.start()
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
        colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
        
        while self.visualizing:
            try:
                cv_image = self.get_cv_image()
                if cv_image is not None:
                    # Draw all detections if multidetect is enabled
                    if self.multidetect and self.last_detections:
                        for i, (data, points, _) in enumerate(self.last_detections):
                            if data and points is not None:
                                color = colors[i % len(colors)]
                                pts = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
                                cv2.polylines(cv_image, [pts], True, color, 3)
                                
                                if pts.shape[0] > 0:
                                    x0, y0 = pts[0, 0]
                                    text_pos = (int(x0), int(y0) - 10)
                                else:
                                    text_pos = (10, 30 + i * 30)
                                cv2.putText(cv_image, f"QR{i+1}: {data}", text_pos, 
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    # Draw single detection for backward compatibility
                    elif self.last_qr_data:
                        data, points = self.last_qr_data
                        if data != '' and points is not None:
                            points = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
                            cv2.polylines(cv_image, [points], True, (0, 255, 0), 3)
                            
                            if points.shape[0] > 0:
                                x0, y0 = points[0, 0]
                                text_pos = (int(x0), int(y0) - 10)
                            else:
                                text_pos = (10, 30)
                            cv2.putText(cv_image, data, text_pos, 
                                      cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    
                    resized_image = cv2.resize(cv_image, size)
                    _image_queue.put((window_name, resized_image))
                time.sleep(0.03) 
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
        if self.multidetect and self.last_detections:
            qr_values = ', '.join([d[0] for d in self.last_detections])
            qr_info = f'{len(self.last_detections)} QRs: {qr_values}'
        else:
            qr_info = self.last_qr_data[0] if self.last_qr_data else 'None'
        
        return f'Width: {self.get_width()}px\n' \
               f'Height: {self.get_height()}px\n' \
               f'Encoding: {self.get_encoding()}\n' \
               f'Step: {self.get_step()} bytes\n' \
               f'Enhance: {self.enhance_search}\n' \
               f'Multidetect: {self.multidetect}\n' \
               f'QR Value(s): {qr_info}'
    
    def subscribe_callback(self, data: Image):
        self.data = data
        
        # Calculate FOV on first frame
        if not hasattr(self, '_fov_calculated'):
            self.calculate_fov()
            self._fov_calculated = True
        
        cv_image = self.get_cv_image()
        if cv_image is not None:
            if self.enhance_search or self.multidetect:
                # Use enhanced detection
                detections = self.detect_qr_enhanced(cv_image)
                self.last_detections = detections
                
                # Update legacy last_qr_data for backward compatibility
                if detections:
                    data, pts, _ = detections[0]
                    self.last_qr_data = (data, pts.tolist() if pts is not None else None)
                else:
                    self.last_qr_data = None
            else:
                # Simple detection
                qr_detection = self.detect_qr(cv_image, apply_filters=False)
                if qr_detection and qr_detection[0]:
                    self.last_qr_data = qr_detection
                    # Also update last_detections for consistency
                    data, pts = qr_detection
                    if data and pts:
                        pts_array = np.array(pts)
                        offset = self.calculate_offset(pts_array, cv_image.shape[1], cv_image.shape[0])
                        self.last_detections = [(data, pts_array, offset)]
                else:
                    self.last_qr_data = None
                    self.last_detections = []

class CameraQRDown(CameraQR):
    TOPIC = '/camera_down'
    
    def __init__(self, drone_name: str, node: Node):
        super().__init__(drone_name, node)
        # Bottom camera typically has wider FOV
        # They are default values. Propriate ones will be calculated on first frame
        self.hfov = 100.0
        self.vfov = 67.7
        # Enhanced detection can be enabled if needed
        self.enhance_search = False
        self.multidetect = False
        # For position tracking
        self.last_offset_data = None
    
    def get_qr_with_offset(self, cv_image: np.ndarray = None) -> tuple[str, tuple[float, float]]:
        """
        Get primary QR code and offset for landing in LOCAL drone coordinates.
        For backward compatibility - returns only first detection.
        """
        if cv_image is None:
            cv_image = self.get_cv_image()
        if cv_image is None:
            return '', None
        
        detections = self.detect_qr_enhanced(cv_image)
        if detections:
            data, _, offset = detections[0]
            self.last_offset_data = (data, offset)
            return data, offset
        return '', None
    
    def get_all_qr_with_offsets(self, cv_image: np.ndarray = None) -> list[tuple[str, tuple[float, float]]]:
        """
        Get all QR codes with offsets for landing in LOCAL drone coordinates.
        Returns list of tuples: (data, (forward_offset, right_offset))
        """
        if cv_image is None:
            cv_image = self.get_cv_image()
        if cv_image is None:
            return []
        
        detections = self.detect_qr_enhanced(cv_image)
        result = []
        for data, _, offset in detections:
            result.append((data, offset))
        return result
    
    def is_qr_centered(self, threshold_percent: float = 10.0, target_data: str = None) -> bool:
        """
        Check if QR code is centered within threshold.
        If target_data is specified, checks specific QR, otherwise checks primary QR.
        """
        cv_image = self.get_cv_image()
        if cv_image is None:
            return False
        
        detections = self.detect_qr_enhanced(cv_image)
        if not detections:
            return False
        
        # Find target QR or use first one
        target_detection = None
        if target_data:
            for data, pts, offset in detections:
                if data == target_data:
                    target_detection = (data, pts, offset)
                    break
        else:
            target_detection = detections[0]
        
        if not target_detection:
            return False
        
        data, _, offset = target_detection
        if not data or offset is None:
            return False
        
        h, w = cv_image.shape[:2]
        # Threshold in pixels (10% of image radius)
        threshold_px = math.sqrt((w/2)**2 + (h/2)**2) * (threshold_percent / 100.0)
        
        # Convert offset to pixels for checking
        offset_x_px = abs(offset[1] / 2.0 * w / math.tan(math.radians(self.hfov/2)))  # right offset
        offset_y_px = abs(offset[0] / 2.0 * h / math.tan(math.radians(self.vfov/2)))  # forward offset
        
        distance_px = math.sqrt(offset_x_px**2 + offset_y_px**2)
        return distance_px < threshold_px
    
    def get_closest_qr(self) -> tuple[str, tuple[float, float]]:
        """
        Get the QR code closest to image center.
        Returns: (data, (forward_offset, right_offset)) or ('', None)
        """
        if not self.last_detections:
            return '', None
        
        # Find QR with minimum distance from center
        min_distance = float('inf')
        closest_qr = None
        
        for data, _, offset in self.last_detections:
            if offset:
                distance = math.sqrt(offset[0]**2 + offset[1]**2)
                if distance < min_distance:
                    min_distance = distance
                    closest_qr = (data, offset)
        
        return closest_qr if closest_qr else ('', None)
    
    def subscribe_callback(self, data: Image):
        """Callback function for depth camera image subscription"""
        return super().subscribe_callback(data)
    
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
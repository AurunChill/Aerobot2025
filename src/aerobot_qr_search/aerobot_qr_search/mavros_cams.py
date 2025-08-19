#!/usr/bin/env python3

"""Camera and depth sensor wrappers with QR detection.

Provides ROS subscribers for RGB camera, downward camera, depth camera
and depth point cloud. Exposes helper methods for QR detection using
pyzbar and OpenCV, offset calculations from image coordinates to local
drone coordinates, and simple conversion utilities for depth/point cloud.
Integrates optionally with a Visualizer instance.
"""

import math
import struct

import cv2
from   cv_bridge import CvBridge
import numpy as np
from   pyzbar.pyzbar import decode as zbar_decode
from   rclpy.node import Node
from   sensor_msgs.msg import Image, PointCloud2

from   aerobot_qr_search.mavros_sensors import MavrosSensor
from   aerobot_qr_search.visualizer import Visualizer


class CameraQR(MavrosSensor):
    """Front-facing camera wrapper with QR code detection.

    Uses OpenCV and pyzbar for detection. Keeps both legacy single-result
    fields (for backward compatibility) and a list of full detections.

    Attributes:
        bridge: CvBridge instance for conversions.
        qr_detector: OpenCV QRCodeDetector instance.
        visualizer: Optional Visualizer instance.
        last_qr_data: Legacy storage for single detection (data, points) or None.
        last_detections: List of tuples (data, points_array, (forward, right)).
        enhance_search: If True, attempt several pre-processing steps.
        multidetect: If True, allow multiple detections per frame.
        hfov, vfov: Camera horizontal/vertical field of view in degrees.
    """

    TOPIC = '/camera'
    msg_type = Image

    def __init__(self, drone_name: str, node: Node, visualizer: Visualizer = None):
        """Initialize camera subscriber and QR tools.

        Args:
            drone_name: Drone topic namespace/prefix.
            node: rclpy Node used to create subscription and logging.
            visualizer: Optional Visualizer instance to receive frames/detections.
        """
        super().__init__(drone_name, node)
        self.bridge = CvBridge()
        self.qr_detector = cv2.QRCodeDetector()
        self.visualizer = visualizer

        # Legacy single detection storage (data, points_list) or None
        self.last_qr_data = None

        # Full detection list: list of (data_str, points_numpy_array, (forward, right))
        self.last_detections = []

        # Flags
        self.enhance_search = False
        self.multidetect = False

        # Default FOV values (may be recalculated on first frame)
        self.hfov = 69.0
        self.vfov = 42.0

        # Detection buffering (not actively used in this refactor but preserved)
        self.detection_buffer = []
        self.buffer_size = 3
        self.last_detection_time = 0
        self.detection_interval = 0.1

    def calculate_fov(self):
        """Calculate horizontal and vertical FOV based on image aspect ratio.

        Fallbacks to conservative defaults for common aspect ratios.
        """
        if hasattr(self, 'data') and self.data:
            width = self.get_width()
            height = self.get_height()
            aspect_ratio = width / height
            if aspect_ratio > 1.4:  # wide aspect (e.g. 16:9)
                self.hfov = 100.0
                self.vfov = 67.7
            else:  # 4:3 or similar
                self.hfov = 69.0
                self.vfov = 42.0
            self.logger.debug(f"Camera FOV calculated: HFOV={self.hfov}°, VFOV={self.vfov}°")

    def get_width(self):
        """Return image width in pixels (fallback to 640)."""
        return self.data.width if hasattr(self, 'data') and self.data else 640

    def get_height(self):
        """Return image height in pixels (fallback to 480)."""
        return self.data.height if hasattr(self, 'data') and self.data else 480

    def get_encoding(self):
        """Return image encoding string (fallback to 'bgr8')."""
        return self.data.encoding if hasattr(self, 'data') and self.data else 'bgr8'

    def get_step(self):
        """Return full row length in bytes (0 if unknown)."""
        return self.data.step if hasattr(self, 'data') and self.data else 0

    def get_image_data(self):
        """Return raw image bytes (empty bytes if none)."""
        return self.data.data if hasattr(self, 'data') and self.data else b''

    def get_cv_image(self):
        """Convert ROS Image to OpenCV BGR image.

        Returns:
            numpy.ndarray or None: BGR image or None if conversion failed.
        """
        try:
            cv_image = self.bridge.imgmsg_to_cv2(self.data, "bgr8")
            return cv_image
        except Exception as e:
            self.logger.debug(f"Error converting image: {e}")
            return None

    def apply_fast_gamma(self, img):
        """Apply a fast gamma-correction LUT to enhance contrast."""
        table = np.array([min(255, int((i / 255.0) ** 0.5 * 255)) for i in range(256)], dtype="uint8")
        return cv2.LUT(img, table)

    def detect_qr_pyzbar(self, img):
        """Detect QR codes using pyzbar.

        Returns:
            list: list of tuples (data_str, points_numpy_array)
        """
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
        except Exception:
            # Silent failure: detection attempt shouldn't crash the pipeline
            pass
        return detections

    def detect_qr_opencv(self, img):
        """Detect QR codes using OpenCV's QRCodeDetector.

        Returns:
            list: list of tuples (data_str, points_numpy_array)
        """
        detections = []
        try:
            if self.multidetect and hasattr(self.qr_detector, 'detectAndDecodeMulti'):
                success, decoded_info, points, _ = self.qr_detector.detectAndDecodeMulti(img)
                if success and decoded_info:
                    for i, data in enumerate(decoded_info):
                        if data and points is not None and i < len(points):
                            detections.append((data, points[i].reshape(-1, 2)))
            else:
                data, points, _ = self.qr_detector.detectAndDecode(img)
                if data and points is not None:
                    detections.append((data, points.reshape(-1, 2)))
        except Exception:
            pass
        return detections

    def calculate_offset(self, pts, img_width, img_height, height_m=2.0):
        """Convert QR corner pixel coordinates to local forward/right offsets.

        Args:
            pts: numpy array shaped (N,2) with corner coordinates.
            img_width: Image width in pixels.
            img_height: Image height in pixels.
            height_m: Assumed QR distance (height) in meters for projection.

        Returns:
            tuple: (forward_offset_m, right_offset_m)
        """
        img_cx, img_cy = img_width / 2.0, img_height / 2.0
        qr_cx = np.mean(pts[:, 0])
        qr_cy = np.mean(pts[:, 1])

        offset_x_px = qr_cx - img_cx
        offset_y_px = qr_cy - img_cy

        angle_x = (offset_x_px / (img_width / 2.0)) * math.radians(self.hfov / 2.0)
        angle_y = (offset_y_px / (img_height / 2.0)) * math.radians(self.vfov / 2.0)

        local_forward = math.tan(angle_y) * height_m
        local_right = math.tan(angle_x) * height_m

        return (local_forward, local_right)

    def detect_qr_enhanced(self, cv_image):
        """Run multiple detection passes (pyzbar + preprocessing) and compute offsets.

        Returns:
            list: list of tuples (data_str, points_numpy_array, (forward, right))
        """
        if cv_image is None:
            return []

        h, w = cv_image.shape[:2]
        all_detections = []
        seen_data = set()

        imgs_to_try = [cv_image]

        if self.enhance_search:
            gamma_img = self.apply_fast_gamma(cv_image)
            imgs_to_try.append(gamma_img)

            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
            sharp_img = cv2.filter2D(cv_image, -1, kernel)
            imgs_to_try.append(sharp_img)

        for img in imgs_to_try:
            detections = self.detect_qr_pyzbar(img)
            for data, pts in detections:
                if data not in seen_data:
                    offset = self.calculate_offset(pts, w, h)
                    all_detections.append((data, pts, offset))
                    seen_data.add(data)
                    if not self.multidetect:
                        return all_detections

        # If no pyzbar results and multidetect enabled, fallback to OpenCV detector
        if self.multidetect and not all_detections:
            for img in imgs_to_try:
                detections = self.detect_qr_opencv(img)
                for data, pts in detections:
                    if data not in seen_data:
                        offset = self.calculate_offset(pts, w, h)
                        all_detections.append((data, pts, offset))
                        seen_data.add(data)
                        if not self.multidetect:
                            return all_detections

        return all_detections

    def get_all_qr_codes(self):
        """Return a copy of all last detections.

        Returns:
            list: list of (data, points_array, (forward, right))
        """
        return self.last_detections.copy()

    def get_primary_qr(self):
        """Return the primary (first) detection or empty defaults.

        Returns:
            tuple: (data, points_array, (forward, right)) or ('', None, None)
        """
        if self.last_detections:
            return self.last_detections[0]
        return '', None, None

    def get_qr_by_data(self, target_data):
        """Find and return detection matching `target_data`.

        Returns:
            tuple: (data, points_array, (forward, right)) or ('', None, None)
        """
        if not self.last_detections:
            return '', None, None
        for data, pts, offset in self.last_detections:
            if data == target_data:
                return data, pts, offset
        return '', None, None

    def detect_qr(self, cv_image, apply_filters=False):
        """Legacy single-result detection for backward compatibility.

        Returns:
            tuple: (data_str, points_list) or ('', None)
        """
        if self.enhance_search or apply_filters:
            detections = self.detect_qr_enhanced(cv_image)
            if detections:
                data, pts, _ = detections[0]
                return data, pts.tolist() if pts is not None else None
            return '', None

        try:
            if cv_image is None:
                return '', None
            data, points, _ = self.qr_detector.detectAndDecode(cv_image)
            return data, points.tolist() if points is not None else None
        except Exception as e:
            self.logger.debug(f"QR detection error: {e}")
            return '', None

    def print_full_info(self):
        """Log full camera detector state for debugging."""
        self.logger.info('-' * 50)
        self.logger.info('CAMERA DATA')
        self.logger.info(str(self))
        self.logger.info('-' * 50)

    def __str__(self):
        """Return a concise string summarizing camera/detection state."""
        if self.multidetect and self.last_detections:
            qr_values = ', '.join([d[0] for d in self.last_detections])
            qr_info = f'{len(self.last_detections)} QRs: {qr_values}'
        else:
            qr_info = self.last_qr_data[0] if self.last_qr_data else 'None'

        return (
            f'Width: {self.get_width()}px\n'
            f'Height: {self.get_height()}px\n'
            f'Encoding: {self.get_encoding()}\n'
            f'Step: {self.get_step()} bytes\n'
            f'Enhance: {self.enhance_search}\n'
            f'Multidetect: {self.multidetect}\n'
            f'QR Value(s): {qr_info}'
        )

    def subscribe_callback(self, data: Image):
        """ROS subscription callback for front camera images.

        Performs FOV calculation on first frame, detects QRs (enhanced or simple),
        updates legacy storage, and optionally forwards frames to the visualizer.
        """
        self.data = data

        if not hasattr(self, '_fov_calculated'):
            self.calculate_fov()
            self._fov_calculated = True

        cv_image = self.get_cv_image()
        if cv_image is None:
            return

        if self.enhance_search or self.multidetect:
            detections = self.detect_qr_enhanced(cv_image)
            self.last_detections = detections
            if detections:
                d, pts, _ = detections[0]
                self.last_qr_data = (d, pts.tolist() if pts is not None else None)
            else:
                self.last_qr_data = None
        else:
            qr_detection = self.detect_qr(cv_image, apply_filters=False)
            if qr_detection and qr_detection[0]:
                self.last_qr_data = qr_detection
                data_val, pts = qr_detection
                if data_val and pts:
                    pts_array = np.array(pts)
                    offset = self.calculate_offset(pts_array, cv_image.shape[1], cv_image.shape[0])
                    self.last_detections = [(data_val, pts_array, offset)]
            else:
                self.last_qr_data = None
                self.last_detections = []

        if self.visualizer:
            self.visualizer.update_camera(cv_image, self.last_detections)


class CameraQRDown(CameraQR):
    """Bottom-facing camera wrapper with QR utilities for landing."""

    TOPIC = '/camera_down'

    def __init__(self, drone_name: str, node: Node, visualizer: Visualizer = None):
        """Initialize bottom camera wrapper and default FOV tuned for downward camera."""
        super().__init__(drone_name, node, visualizer)
        self.hfov = 100.0
        self.vfov = 67.7
        self.enhance_search = False
        self.multidetect = False
        self.last_offset_data = None

    def get_qr_with_offset(self, cv_image=None):
        """Return primary QR data and offset for landing (single result).

        Args:
            cv_image: Optional pre-converted OpenCV image. If None, uses the latest frame.

        Returns:
            tuple: (data_str, (forward_offset, right_offset)) or ('', None)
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

    def get_all_qr_with_offsets(self, cv_image=None):
        """Return all detected QRs with offsets for landing.

        Returns:
            list: list of tuples (data_str, (forward_offset, right_offset))
        """
        if cv_image is None:
            cv_image = self.get_cv_image()
        if cv_image is None:
            return []

        detections = self.detect_qr_enhanced(cv_image)
        result = []
        for data, _, offset in detections:
            if offset is not None:
                scaled_offset = (offset[0] * 1.05, offset[1] * 1.05)
                result.append((data, scaled_offset))
            else:
                result.append((data, None))
        return result

    def is_qr_centered(self, threshold_percent=10.0, target_data=None):
        """Check if a QR code is centered within a threshold.

        Args:
            threshold_percent: Tolerance as percent of image radius.
            target_data: Optional data string to check a specific QR; otherwise primary QR.

        Returns:
            bool: True if the target QR is within threshold from image center.
        """
        cv_image = self.get_cv_image()
        if cv_image is None:
            return False

        detections = self.detect_qr_enhanced(cv_image)
        if not detections:
            return False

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
        threshold_px = math.sqrt((w / 2.0) ** 2 + (h / 2.0) ** 2) * (threshold_percent / 100.0)

        # Convert offsets back to pixel approximation
        offset_x_px = abs(offset[1] / 2.0 * w / math.tan(math.radians(self.hfov / 2.0)))
        offset_y_px = abs(offset[0] / 2.0 * h / math.tan(math.radians(self.vfov / 2.0)))

        distance_px = math.sqrt(offset_x_px ** 2 + offset_y_px ** 2)
        return distance_px < threshold_px

    def get_closest_qr(self):
        """Return the detection closest to image center.

        Returns:
            tuple: (data_str, (forward_offset, right_offset)) or ('', None)
        """
        if not self.last_detections:
            return '', None

        min_distance = float('inf')
        closest_qr = None

        for data, _, offset in self.last_detections:
            if offset:
                distance = math.sqrt(offset[0] ** 2 + offset[1] ** 2)
                if distance < min_distance:
                    min_distance = distance
                    closest_qr = (data, offset)

        return closest_qr if closest_qr else ('', None)

    def subscribe_callback(self, data: Image):
        """Callback for downward camera: runs detection and updates visualizer_down.

        Note:
            This method intentionally does not call super().subscribe_callback
            to avoid sending bottom camera frames to the front-camera visualizer.
        """
        self.data = data

        if not hasattr(self, '_fov_calculated'):
            self.calculate_fov()
            self._fov_calculated = True

        cv_image = self.get_cv_image()
        if cv_image is None:
            return

        if self.enhance_search or self.multidetect:
            detections = self.detect_qr_enhanced(cv_image)
            self.last_detections = detections
            if detections:
                d, pts, _ = detections[0]
                self.last_qr_data = (d, pts.tolist() if pts is not None else None)
            else:
                self.last_qr_data = None
        else:
            qr_detection = self.detect_qr(cv_image, apply_filters=False)
            if qr_detection and qr_detection[0]:
                self.last_qr_data = qr_detection
                data_val, pts = qr_detection
                if data_val and pts:
                    pts_array = np.array(pts)
                    offset = self.calculate_offset(pts_array, cv_image.shape[1], cv_image.shape[0])
                    self.last_detections = [(data_val, pts_array, offset)]
            else:
                self.last_qr_data = None
                self.last_detections = []

        if self.visualizer:
            # Use dedicated bottom-camera visualizer entry
            self.visualizer.update_camera_down(cv_image, self.last_detections)


class DepthCamera(MavrosSensor):
    """Depth image subscriber and utilities.

    Converts ROS depth image encodings to float32 numpy arrays (meters)
    and provides simple min/max statistics.
    """

    TOPIC = '/depth_camera'
    msg_type = Image

    def __init__(self, drone_name: str, node: Node, visualizer: Visualizer = None):
        """Initialize depth camera wrapper."""
        super().__init__(drone_name, node)
        self.bridge = CvBridge()
        self.visualizer = visualizer

    def get_width(self):
        """Return depth image width (default 256)."""
        return self.data.width if hasattr(self, 'data') and self.data else 256

    def get_height(self):
        """Return depth image height (default 256)."""
        return self.data.height if hasattr(self, 'data') and self.data else 256

    def get_encoding(self):
        """Return encoding string (default '32FC1')."""
        return self.data.encoding if hasattr(self, 'data') and self.data else '32FC1'

    def get_depth_image(self):
        """Convert ROS depth Image to numpy array in meters.

        Returns:
            numpy.ndarray or None: depth image in meters or None on error.
        """
        try:
            if self.data.encoding == "32FC1":
                depth_image = self.bridge.imgmsg_to_cv2(self.data, "32FC1")
            elif self.data.encoding == "16UC1":
                depth_image = self.bridge.imgmsg_to_cv2(self.data, "16UC1")
                depth_image = depth_image.astype(np.float32) / 1000.0
            else:
                depth_image = self.bridge.imgmsg_to_cv2(self.data, "passthrough")
            return depth_image
        except Exception as e:
            self.logger.info(f"Error converting depth image: {e}")
            return None

    def get_max_depth(self):
        """Return maximum finite positive depth in the image (meters)."""
        depth_img = self.get_depth_image()
        if depth_img is not None:
            valid_depths = depth_img[np.isfinite(depth_img) & (depth_img > 0)]
            return float(np.max(valid_depths)) if len(valid_depths) > 0 else 0.0
        return 0.0

    def get_min_depth(self):
        """Return minimum finite positive depth in the image (meters)."""
        depth_img = self.get_depth_image()
        if depth_img is not None:
            valid_depths = depth_img[np.isfinite(depth_img) & (depth_img > 0)]
            return float(np.min(valid_depths)) if len(valid_depths) > 0 else 0.0
        return 0.0

    def print_full_info(self):
        """Log full depth camera info for debugging."""
        self.logger.info('-' * 50)
        self.logger.info('DEPTH CAMERA DATA')
        self.logger.info(str(self))
        self.logger.info('-' * 50)

    def __str__(self):
        """Return a human-friendly summary of depth camera stats."""
        min_depth = self.get_min_depth()
        max_depth = self.get_max_depth()
        return (
            f'Width: {self.get_width()}px\n'
            f'Height: {self.get_height()}px\n'
            f'Encoding: {self.get_encoding()}\n'
            f'Min Depth: {min_depth:.2f}m\n'
            f'Max Depth: {max_depth:.2f}m'
        )

    def subscribe_callback(self, data: Image):
        """Store latest depth image and forward converted depth to visualizer."""
        self.data = data
        if self.visualizer:
            depth_image = self.get_depth_image()
            if depth_image is not None:
                self.visualizer.update_depth(depth_image)


class DepthCloud(MavrosSensor):
    """PointCloud2 wrapper for simple point extraction."""

    TOPIC = '/depth/cloud'
    msg_type = PointCloud2

    def __init__(self, drone_name: str, node: Node):
        """Initialize depth cloud subscriber."""
        super().__init__(drone_name, node)

    def get_width(self):
        """Return cloud width (0 if unknown)."""
        return self.data.width if hasattr(self, 'data') and self.data else 0

    def get_height(self):
        """Return cloud height (0 if unknown)."""
        return self.data.height if hasattr(self, 'data') and self.data else 0

    def get_point_step(self):
        """Return point_step in bytes (0 if unknown)."""
        return self.data.point_step if hasattr(self, 'data') and self.data else 0

    def get_row_step(self):
        """Return row_step in bytes (0 if unknown)."""
        return self.data.row_step if hasattr(self, 'data') and self.data else 0

    def is_dense(self):
        """Return True if point cloud has no invalid points."""
        return self.data.is_dense if hasattr(self, 'data') and self.data else False

    def get_points(self):
        """Extract XYZ points from PointCloud2 payload.

        Returns:
            list: list of (x, y, z) tuples where values are finite floats.
        """
        if not hasattr(self, 'data') or not self.data:
            return []

        points = []
        point_step = self.data.point_step
        raw = self.data.data
        for i in range(0, len(raw), point_step):
            if i + 12 <= len(raw):
                x, y, z = struct.unpack('fff', raw[i:i + 12])
                if not (math.isnan(x) or math.isnan(y) or math.isnan(z)):
                    points.append((x, y, z))
        return points

    def print_full_info(self):
        """Log full point cloud summary for debugging."""
        self.logger.info('-' * 50)
        self.logger.info('DEPTH CLOUD DATA')
        self.logger.info(str(self))
        self.logger.info('-' * 50)

    def __str__(self):
        """Return a readable summary of the current point cloud."""
        points = self.get_points()
        num_points = len(points)
        return (
            f'Width: {self.get_width()}\n'
            f'Height: {self.get_height()}\n'
            f'Point Step: {self.get_point_step()} bytes\n'
            f'Row Step: {self.get_row_step()} bytes\n'
            f'Is Dense: {self.is_dense()}\n'
            f'Number of Points: {num_points}'
        )

    def subscribe_callback(self, data: PointCloud2):
        """Store latest PointCloud2 message."""
        self.data = data
        # self.print_full_info()

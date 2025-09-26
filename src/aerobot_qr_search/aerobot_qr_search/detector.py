from datetime import datetime
import math
from pathlib import Path

import cv2
import numpy as np


class YOLOShapeDetector:

    def __init__(self, 
        model_path='/home/aurun/Firmware2/src/aerobot_qr_search/yolo12n.onnx', 
        save_dir='/home/aurun/Firmware2/src/aerobot_qr_search/task2_data/',
        conf_threshold=0.5, nms_threshold=0.4, hfov=69.0, vfov=42.0,
        logger=None
    ):
        self.logger = logger
        self.model_path = Path(model_path)
        self.save_dir = Path(save_dir)
        
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        
        self.net = cv2.dnn.readNetFromONNX(str(self.model_path))
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        
        self.class_names = {
            0: 'sph_blue',
            1: 'sph_green', 
            2: 'sph_red',
            3: 'sph_yellow',
            4: 'sqr_blue',
            5: 'sqr_green',
            6: 'sqr_red',
            7: 'sqr_yellow',
            8: 'tri_blue',
            9: 'tri_green',
            10: 'tri_red',
            11: 'tri_yellow'
        }
        
        self.color_shape_map = {
            'sph_blue': ('Blue', 'Circle'),
            'sph_green': ('Green', 'Circle'),
            'sph_red': ('Red', 'Circle'),
            'sph_yellow': ('Yellow', 'Circle'),
            'sqr_blue': ('Blue', 'Square'),
            'sqr_green': ('Green', 'Square'),
            'sqr_red': ('Red', 'Square'),
            'sqr_yellow': ('Yellow', 'Square'),
            'tri_blue': ('Blue', 'Triangle'),
            'tri_green': ('Green', 'Triangle'),
            'tri_red': ('Red', 'Triangle'),
            'tri_yellow': ('Yellow', 'Triangle')
        }
        
        self.hfov = hfov
        self.vfov = vfov
        
        self.detection_counter = 0
    
    def detect_shapes(self, image: np.ndarray) -> tuple[list, list, list]:
        """
        Detect shapes in the given image.

        Args:
            image (np.ndarray): RGB image (height, width, 3)

        Returns:
            tuple[list, list, list]: List of detected shapes, list of their colors and list of their types
        """
        if image is None:
            return [], [], []
        
        blob = cv2.dnn.blobFromImage(image, 1/255.0, (640, 640), swapRB=True, crop=False)
        self.net.setInput(blob)
        
        outputs = self.net.forward()
        
        return self._process_detections(outputs[0], image.shape[:2])
    
    def _process_detections(self, output: np.ndarray, image_shape: tuple[int, int]) -> tuple[list, list, list]:
        """
        Process detection output and return detected shapes, their colors and types.

        Args:
            output (np.ndarray): Detection output from the neural network
            image_shape (tuple[int, int]): Shape of the input image (height, width)

        Returns:
            tuple[list, list, list]: List of detected shapes, list of their colors and list of their types
        """
        predictions = output.T  # (8, 8400) -> (8400, 8)
        
        boxes = []
        scores = []
        class_ids = []
        
        for prediction in predictions:
            # First 4 elements are bbox coordinates
            cx, cy, w, h = prediction[:4]
            
            # Next 4 elements are scores for 12 classes
            class_scores = prediction[4:16]
            
            # Find the class with the maximum score
            max_score = np.max(class_scores)
            class_id = np.argmax(class_scores)
            
            # Filter by confidence threshold
            # self.logger.debug(f"Confidence: {max_score}")
            if max_score >= self.conf_threshold:
                # Convert coordinates from pixels to normalized values
                x = int(cx - w/2)
                y = int(cy - h/2)
                width = int(w)
                height = int(h)
                
                boxes.append([x, y, width, height])
                scores.append(float(max_score))
                class_ids.append(int(class_id))
        
        # Apply Non-Maximum Suppression
        if len(boxes) > 0:
            indices = cv2.dnn.NMSBoxes(boxes, scores, self.conf_threshold, self.nms_threshold)
            
            if len(indices) > 0:
                indices = indices.flatten()
                boxes = [boxes[i] for i in indices]
                scores = [scores[i] for i in indices]
                class_ids = [class_ids[i] for i in indices]
        
        return boxes, scores, class_ids
    
    def calculate_world_coordinates(self, bbox_center_px, image_shape, drone_position, 
                                  drone_pitch=0.0, drone_roll=0.0, altitude=None):
        img_height, img_width = image_shape
        px_x, px_y = bbox_center_px
        
        # 1. Convert pixels to angles relative to the camera center
        img_center_x = img_width / 2.0
        img_center_y = img_height / 2.0
        
        # Offset from the center in pixels
        offset_x_px = px_x - img_center_x
        offset_y_px = px_y - img_center_y
        
        # Convert to angles (radians)
        angle_x = (offset_x_px / (img_width / 2.0)) * math.radians(self.hfov / 2.0)
        angle_y = (offset_y_px / (img_height / 2.0)) * math.radians(self.vfov / 2.0)
        
        # 2. Compensate for drone tilt (rotation matrix)
        pitch_rad = math.radians(drone_pitch)
        roll_rad = math.radians(drone_roll)
        
        # Create a unit direction vector from the camera
        # In the camera coordinate system: X - right, Y - down, Z - forward
        ray_x = math.tan(angle_x)
        ray_y = math.tan(angle_y)  
        ray_z = 1.0  # unit length forward
        
        # Apply the rotation matrix to compensate for drone tilt
        # First rotate around Y (pitch), then around X (roll)
        
        # Rotate around Y axis (pitch)
        ray_x_rot = ray_x * math.cos(pitch_rad) + ray_z * math.sin(pitch_rad)
        ray_z_rot = -ray_x * math.sin(pitch_rad) + ray_z * math.cos(pitch_rad)
        ray_y_rot = ray_y
        
        # Rotate around X axis (roll)
        ray_x_final = ray_x_rot
        ray_y_final = ray_y_rot * math.cos(roll_rad) - ray_z_rot * math.sin(roll_rad)
        ray_z_final = ray_y_rot * math.sin(roll_rad) + ray_z_rot * math.cos(roll_rad)
        
        # 3. Project the ray onto the ground plane
        height = altitude if altitude is not None else abs(drone_position[2])
        
        if ray_z_final <= 0:
            # The ray is directed upwards or horizontally - projection is impossible
            return None, None
        
        # Find the point of intersection of the ray with the ground plane
        # Parameteric equation of the ray: P = drone_pos + t * ray_direction
        # At z = 0 (ground): t = -drone_height / ray_z_final
        t = -height / ray_z_final
        
        # Local coordinates of the point on the ground relative to the drone
        local_x = ray_x_final * t
        local_y = ray_y_final * t
        
        # 4. Convert to world coordinates (relative to the origin)
        world_x = drone_position[0] + local_y  # local_y corresponds to forward in NED
        world_y = drone_position[1] + local_x  # local_x corresponds to right in NED
        
        return world_x, world_y
    
    def process_image(
            self, cv_image: np.ndarray, drone_position: tuple[float, float, float], 
            drone_pitch: float = 0.0, drone_roll: float = 0.0, altitude: float = None
        ) -> tuple[bool, list[tuple[float, float]], np.ndarray]: # Returns is detected something on image and coords of object
        if cv_image is None:
            return False, [], None
        
        # Detect shapes
        boxes, scores, class_ids = self.detect_shapes(cv_image)
        # self.logger.debug(f"Detected {len(boxes)} shapes")
        
        if not boxes:
            return False, [], None
        
        # Create a copy of the image for drawing
        result_image = cv_image.copy()
        result_coords = []
        
        # Process each detected shape
        for box, score, class_id in zip(boxes, scores, class_ids):
            x, y, w, h = box
            
            # Center of bbox
            bbox_center = (x + w // 2, y + h // 2)
            
            # Calculate world coordinates
            world_x, world_y = self.calculate_world_coordinates(
                bbox_center, cv_image.shape[:2], drone_position, 
                drone_pitch, drone_roll, altitude
            )
            
            result_coords.append((world_x, world_x))
            # Get information about the shape
            class_name = self.class_names.get(class_id, 'unknown')
            color, shape = self.color_shape_map.get(class_name, ('Unknown', 'Unknown'))
            
            # Draw bbox
            cv2.rectangle(result_image, (x, y), (x + w, y + h), (0, 255, 0), 3)
            
            # Prepare text
            if world_x is not None and world_y is not None:
                info_text = [
                    f"Shape: {shape}",
                    f"Color: {color}", 
                    f"Coordinates:",
                    f"x = {world_x:.2f} m",
                    f"y = {world_y:.2f} m",
                    f"Confidence: {score:.2f}"
                ]
            else:
                info_text = [
                    f"Shape: {shape}",
                    f"Color: {color}",
                    "Coordinates: n/a",
                    f"Confidence: {score:.2f}"
                ]
            
            # Draw text with background
            text_y = y - 10
            for line in info_text:
                text_size = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                
                # Background for text
                cv2.rectangle(result_image, 
                             (x, text_y - text_size[1] - 5), 
                             (x + text_size[0] + 10, text_y + 5), 
                             (0, 0, 0), -1)
                
                # Text
                cv2.putText(result_image, line, (x + 5, text_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                text_y -= (text_size[1] + 8)
        
        return True, result_coords, result_image
    
    def save_image(self, image):
        """Save the image with detections to the results folder"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.detection_counter += 1
        
        filename = f"detection_{timestamp}_{self.detection_counter:03d}.jpg"
        filepath = self.save_dir / filename
        
        success = cv2.imwrite(str(filepath), image)
        
        if success:
            print(f"Detection saved: {filepath}")
        else:
            print(f"Error saving: {filepath}")

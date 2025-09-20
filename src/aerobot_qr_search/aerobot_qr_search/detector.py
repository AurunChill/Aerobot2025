from datetime import datetime
import math
from pathlib import Path

import cv2
import numpy as np


class YOLOShapeDetector:

    def __init__(self, 
        model_path='/home/aurun/Firmware2/src/aerobot_qr_search/yolo12n_simv1_best.onnx', 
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
            0: 'blue_circle',
            1: 'green_circle', 
            2: 'green_square',
            3: 'red_triangle'
        }
        
        self.color_shape_map = {
            'blue_circle': ('Синий', 'Круг'),
            'green_circle': ('Зеленый', 'Круг'),
            'green_square': ('Зеленый', 'Квадрат'),
            'red_triangle': ('Красный', 'Треугольник')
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
            
            # Next 4 elements are scores for 4 classes
            class_scores = prediction[4:8]  # only 4 classes, not 80
            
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
        ):
        if cv_image is None:
            return False
        
        # Detect shapes
        boxes, scores, class_ids = self.detect_shapes(cv_image)
        # self.logger.debug(f"Detected {len(boxes)} shapes")
        
        if not boxes:
            return False
        
        # Create a copy of the image for drawing
        result_image = cv_image.copy()
        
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
        
        # Save the result
        self._save_detection_image(result_image)
        return True
    
    def _save_detection_image(self, image):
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


from ultralytics import YOLO


def test_yolo12_model():
    """Тестирование модели yolo12n_simv1_best.pt"""
    
    # Пути
    base_dir = Path('/home/aurun/Firmware2/src/aerobot_qr_search')
    model_path = base_dir / 'yolo12n_simv1_best.pt'
    test_dir = base_dir / 'test_screens'
    results_dir = base_dir / 'yolo12_test_results'
    
    # Проверяем файлы
    if not model_path.exists():
        print(f"ОШИБКА: Модель не найдена - {model_path}")
        return False
    
    if not test_dir.exists():
        print(f"ОШИБКА: Папка test_screens не найдена - {test_dir}")
        return False
    
    # Создаем папку результатов
    results_dir.mkdir(exist_ok=True)
    
    print("="*50)
    print("ТЕСТ МОДЕЛИ yolo12n_simv1_best.pt")
    print("="*50)
    
    # Загружаем модель
    try:
        model = YOLO(str(model_path))
        print("✓ Модель загружена успешно")
    except Exception as e:
        print(f"ОШИБКА загрузки модели: {e}")
        return False
    
    # Классы
    class_names = {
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
        11: 'tri_yellow',
    }
    
    # Ищем изображения
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    test_images = [f for f in test_dir.iterdir() 
                   if f.is_file() and f.suffix.lower() in image_extensions]
    
    if not test_images:
        print(f"ОШИБКА: Изображения не найдены в {test_dir}")
        return False
    
    print(f"✓ Найдено {len(test_images)} изображений")
    print("-"*50)
    
    # Тестируем каждое изображение
    total_detections = 0
    
    for i, img_path in enumerate(test_images):
        print(f"\n[{i+1}/{len(test_images)}] {img_path.name}")
        
        # Загружаем изображение
        cv_image = cv2.imread(str(img_path))
        if cv_image is None:
            print("  ОШИБКА: не удалось загрузить")
            continue
        
        print(f"  Размер: {cv_image.shape[1]}x{cv_image.shape[0]}")
        
        try:
            # Детекция с низким порогом
            results = model(cv_image, conf=0.2, verbose=False)
            
            if results and len(results) > 0:
                result = results[0]
                
                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    scores = result.boxes.conf.cpu().numpy()
                    class_ids = result.boxes.cls.cpu().numpy().astype(int)
                    
                    print(f"  ✓ Найдено: {len(boxes)} объектов")
                    total_detections += 1
                    
                    # Выводим детекции
                    for j, (box, score, class_id) in enumerate(zip(boxes, scores, class_ids)):
                        class_name = class_names.get(class_id, f'class_{class_id}')
                        x1, y1, x2, y2 = box
                        print(f"    {j+1}. {class_name}: {score:.3f} "
                              f"[{int(x1)}, {int(y1)}, {int(x2-x1)}, {int(y2-y1)}]")
                    
                    # Сохраняем результат
                    result_image = cv_image.copy()
                    for box, score, class_id in zip(boxes, scores, class_ids):
                        x1, y1, x2, y2 = box
                        class_name = class_names.get(class_id, f'class_{class_id}')
                        
                        # Рисуем bbox
                        cv2.rectangle(result_image, (int(x1), int(y1)), 
                                    (int(x2), int(y2)), (0, 255, 0), 2)
                        
                        # Подпись
                        label = f'{class_name}: {score:.2f}'
                        cv2.putText(result_image, label, (int(x1), int(y1) - 10),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    
                    # Сохраняем
                    save_path = results_dir / f'result_{img_path.name}'
                    cv2.imwrite(str(save_path), result_image)
                    print(f"  Сохранено: {save_path}")
                    
                else:
                    print("  - Объекты не найдены")
            else:
                print("  - Результаты пусты")
                
        except Exception as e:
            print(f"  ОШИБКА детекции: {e}")
    
    # Итоги
    print(f"\n{'='*50}")
    print("РЕЗУЛЬТАТЫ:")
    print(f"Обработано изображений: {len(test_images)}")
    print(f"Найдены объекты на: {total_detections} изображениях")
    print(f"Результаты сохранены в: {results_dir}")
    print("="*50)
    
    return True

if __name__ == "__main__":
    test_yolo12_model()
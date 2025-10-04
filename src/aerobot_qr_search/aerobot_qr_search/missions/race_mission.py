import cv2
import numpy as np
from   enum import Enum
import math
import time

from   shapely.geometry import LineString, Point

from   aerobot_qr_search.drone import Drone
from   aerobot_qr_search.missions.missions import Mission
from   aerobot_qr_search.global_local import GlobalLocal
from   aerobot_qr_search.detection import get_ring_height_adjustment


class State(Enum):
    TAKEOFF = 'takeoff'
    FOLLOW_LINE = 'follow_line'
    MOVE_LOG = 'avoid_log'
    LAND = 'land'


class RaceMission(Mission):
    START_SPEED = 0.1
    FORWARD_SPEED = 0.73 # 0.8 is safe
    ADJUST_SPEED = 1.5
    CORRECTION_ANGLE_CONST = 25

    LOG_TRIGGER_DIST = 1.85
    START_POINT_RANGE = 2.5

    HEIGHT = 0.97

    def __init__(self, drone: Drone):
        super().__init__(name='Race mission', drone=drone)
        self.state: State = None
        self.is_started: bool = True
        self.is_right = True

        self._prev_angle = 0

        self._state_timer = self.drone.node.create_timer(1, lambda: self.logger.info(f'Current state: {self.state}'))

        self._switch_start_timer = self.drone.node.create_timer(30, self.switch_start_flag_cb)
        self._detect_landing_timer = self.drone.node.create_timer(1, self.detect_landing_cb)

    def on_mission_start(self):
        self.drone.height = self.HEIGHT
        self.drone.safe_speed = True
        self.state = State.TAKEOFF

    def on_mission_end(self):
        self.logger.warning('Mission is ended')
        self._switch_start_timer.cancel()
        self._detect_landing_timer.cancel()
        while True:
            pass

    def on_setpoint_callback(self):
        if self.state is None:
            return
        
        match self.state:
            case State.TAKEOFF: self._process_takeoff()
            case State.FOLLOW_LINE: self._process_follow_line()
            case State.MOVE_LOG: self._process_move_log()
            case State.LAND: self._process_land()

    def _process_takeoff(self):
        self.logger.info(f'Height: {round(self.drone.info_sens.position.z, 1)}m/{self.HEIGHT}m')
        self.drone.move(forward_speed=self.START_SPEED, side_speed=0)
        if self.drone.at_height:
            self._detect_timer = self.drone.node.create_timer(0.2, self.detect_callback_cb)
            self.state = State.FOLLOW_LINE
    
    def _process_follow_line(self):
        image = self.drone.camera_down.get_cv_image()
        angle, adj_coef = self.line_adjustments(image=image)

        self.is_right = False if adj_coef < 0 else True
        self._prev_angle = angle

        self.drone.move(forward_speed=self.FORWARD_SPEED, side_speed=self.ADJUST_SPEED * adj_coef)
        const = self.CORRECTION_ANGLE_CONST if angle > 0 else -self.CORRECTION_ANGLE_CONST
        self.drone.rotate_to(degree=angle + const)

    def _process_move_log(self):
        self.drone.update_navigation()
        if self.drone.at_end:
            self.state = State.FOLLOW_LINE

    def _process_land(self):
        self.drone.update_navigation()
        if self.drone.at_end:
            self.state = None
            self.drone.land_client.land(land_callback)
            self.stop()

    def detect_callback_cb(self):
        if self.state in [State.MOVE_LOG]:
            return
        
        front_image = self.drone.camera.get_cv_image()
        
        height_adjustment = get_ring_height_adjustment(front_image)
        
        if abs(height_adjustment) > 0:
            current_height = self.drone.height
            new_height = current_height + height_adjustment * 0.3  # Плавная коррекция
            
            new_height = max(0.5, min(2.5, new_height))
            self.drone.height = new_height
            
            self.logger.info(f"Ring detected! Height adjustment: {height_adjustment:.2f}, New height: {new_height:.2f}m")
        else:
            self.drone.height = self.HEIGHT
        
        dc, ac = self.drone.lidar.get_near_obstacle_point()
        okay_ang = 1 > ac > -1
        width = self.drone.lidar.get_near_obst_width()

        if width is None:
            return
        
        self.logger.info(f'Near width: {round(width, 2)}')
        
        if width > 0.12 and dc < self.LOG_TRIGGER_DIST and okay_ang:
            self.drone.abs_rotate_to(self.drone.info_sens.get_yaw())
            position = self.drone.info_sens.position
            if self.is_right:
                self.drone.path = LineString([
                    Point(position.x, position.y),
                    self.get_relative_point(dc, 2),
                    self.get_relative_point(dc + 1, 1.75),
                    self.get_relative_point(dc + 1.25, 0.85)
                ])
            else:
                self.drone.path = LineString([
                    Point(position.x, position.y),
                    self.get_relative_point(dc, -1.2),
                    self.get_relative_point(dc + 1, -1),
                    self.get_relative_point(dc + 1.25, 0.85)
                ])
            self.state = State.MOVE_LOG
            

    def detect_landing_cb(self):
        position = self.drone.info_sens.position
        land_dist = math.hypot(position.x, position.y)
        if land_dist < self.START_POINT_RANGE and not self.is_started:
            self.drone.path = Point(0, 0)
            self.state = State.LAND

    def switch_start_flag_cb(self):
        self.logger.warning(f'Switching is_started flag to False!')
        self.is_started = False
        self._switch_start_timer.cancel()
    

    ############################
    ########## HELPERS #########
    ############################

    def line_adjustments(self, image: np.ndarray) -> tuple[float, float]:
        """
        Определяет корректировки для следования по линии.
        Возвращает (angle_correction, horizontal_coef), где:
        - angle_correction: угол поворота в градусах для следования направлению линии
        - horizontal_coef: коэффициент горизонтального смещения от -1 до 1
        """
        if image is None or image.size == 0:
            return 0.0, 0.0
        
        try:
            height, width = image.shape[:2]
            
            # 1. Предобработка изображения
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Улучшение контраста
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            
            # Адаптивная бинаризация
            binary = cv2.adaptiveThreshold(
                enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY_INV, 11, 2
            )
            
            # Морфологические операции
            kernel = np.ones((3, 3), np.uint8)
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            
            # 2. Находим линию в верхней части (для горизонтальной корректировки)
            top_section_height = height // 3
            top_section = binary[0:top_section_height, :]
            top_pixels = np.where(top_section > 0)
            
            if len(top_pixels[0]) == 0:
                return 0.0, 0.0
            
            # Центр линии в верхней части - используем все пиксели для большей стабильности
            top_center_x = np.mean(top_pixels[1]) if len(top_pixels[1]) > 0 else width / 2
            
            # 3. Находим линию в нижней части (для определения угла)
            bottom_section_height = height // 4  # Увеличили область для лучшего определения угла
            bottom_section = binary[height - bottom_section_height:height, :]
            bottom_pixels = np.where(bottom_section > 0)
            
            if len(bottom_pixels[0]) == 0:
                # Если нет линии внизу, используем только горизонтальную корректировку
                offset_x = top_center_x - (width / 2)
                max_offset = width / 2
                
                # УЛУЧШЕННАЯ ФОРМУЛА: кубическая функция для более агрессивного отклика
                normalized_offset = offset_x / max_offset
                # Кубическая функция дает более сильный отклик при больших отклонениях
                horizontal_coef = math.copysign(abs(normalized_offset) ** 1.5, normalized_offset) * 2.0
                horizontal_coef = max(-1.0, min(1.0, horizontal_coef))
                
                return 0.0, -horizontal_coef
            
            # Центр линии в нижней части
            bottom_center_x = np.mean(bottom_pixels[1]) if len(bottom_pixels[1]) > 0 else width / 2
            
            # 4. УЛУЧШЕННЫЙ РАСЧЕТ ГОРИЗОНТАЛЬНОГО КОЭФФИЦИЕНТА
            image_center_x = width / 2
            offset_x = top_center_x - image_center_x
            max_offset = width / 2
            
            # НЕЛИНЕЙНАЯ ФОРМУЛА для более агрессивной коррекции:
            normalized_offset = offset_x / max_offset
            
            # Комбинированная формула: линейная часть + кубическая для больших отклонений
            if abs(normalized_offset) < 0.3:
                # Малые отклонения - линейная коррекция
                horizontal_coef = normalized_offset * 2.5
            else:
                # Большие отклонения - более агрессивная кубическая коррекция
                horizontal_coef = math.copysign(abs(normalized_offset) ** 1.3, normalized_offset) * 2.2
            
            horizontal_coef = max(-1.0, min(1.0, horizontal_coef))
            
            # 5. УЛУЧШЕННЫЙ РАСЧЕТ УГЛА ПОВОРОТА
            # Используем более точные координаты для вектора
            top_y = top_section_height // 2  # Средняя точка верхней секции
            bottom_y = height - bottom_section_height // 2  # Средняя точка нижней секции
            
            # Вектор от верхней точки к нижней
            vector_x = bottom_center_x - top_center_x
            vector_y = bottom_y - top_y
            
            # Вычисляем угол в радианах, затем в градусах
            if abs(vector_y) > 10:  # Избегаем деления на ноль и малых значений
                angle_rad = math.atan2(vector_x, vector_y)
                angle_deg = math.degrees(angle_rad)
            else:
                angle_deg = 0.0
            
            # Ограничиваем угол разумными пределами и добавляем небольшой коэффициент усиления
            angle_deg = max(-35.0, min(35.0, angle_deg * 1.2))
            
            # 6. ДОПОЛНИТЕЛЬНО: если угол большой, усиливаем горизонтальную коррекцию
            if abs(angle_deg) > 15:
                horizontal_coef *= 1.3
                horizontal_coef = max(-1.0, min(1.0, horizontal_coef))
            
            return angle_deg, -horizontal_coef
            
        except Exception as e:
            print(f"Error in line_adjustments: {e}")
            return 0.0, 0.0
        
    def get_relative_point(self, forward_m: float, side_m: float) -> Point:
        position = self.drone.info_sens.position
        yaw = math.radians(self.drone.info_sens.get_yaw())

        # Правильные формулы для смещения вперед и вбок
        x_global = position.x + forward_m * math.sin(yaw) + side_m * math.cos(yaw)
        y_global = position.y + forward_m * math.cos(yaw) - side_m * math.sin(yaw)

        return Point(x_global, y_global)
    
    def calculate_perpendicular_point(self,
            distance_to_tangent: float, angle_to_tangent: float, 
            perpendicular_distance: float, side: str = 'left'
    ) -> tuple[float, float]:
        """
        Вычисляет точку на перпендикуляре к касательной.
        
        Args:
            distance_to_tangent: расстояние до точки касания
            angle_to_tangent: угол до точки касания в радианах
            perpendicular_distance: расстояние по перпендикуляру
            side: 'left' или 'right' - с какой стороны от касательной
        
        Returns:
            tuple[float, float]: (расстояние, угол) до вычисленной точки
        """
        # Вычисляем координаты точки касания в системе дрона
        x_t = distance_to_tangent * math.cos(angle_to_tangent)
        y_t = distance_to_tangent * math.sin(angle_to_tangent)
        
        # Единичный вектор касательной (направление касательной)
        tangent_dir_x = -math.sin(angle_to_tangent)
        tangent_dir_y = math.cos(angle_to_tangent)
        
        # Выбираем направление перпендикуляра в зависимости от стороны
        if side == 'left':
            # Перпендикуляр влево от касательной
            perp_x = -tangent_dir_y
            perp_y = tangent_dir_x
        else:  # 'right'
            # Перпендикуляр вправо от касательной  
            perp_x = tangent_dir_y
            perp_y = -tangent_dir_x
        
        # Вычисляем координаты точки на перпендикуляре
        x_p = x_t + perpendicular_distance * perp_x
        y_p = y_t + perpendicular_distance * perp_y
        
        # Вычисляем расстояние и угол до новой точки
        distance_p = math.sqrt(x_p**2 + y_p**2)
        angle_p = math.atan2(y_p, x_p)
        
        return distance_p, angle_p


    def detect_ring_height_adjustment(self, front_camera_image: np.ndarray) -> float:
        """
        Detect ring in front camera and calculate height adjustment coefficient.
        Returns: -1.0 (need to go down) to +1.0 (need to go up), 0.0 no adjustment
        """
        if front_camera_image is None or front_camera_image.size == 0:
            return 0.0
        
        try:
            # Convert to HSV for better color segmentation
            hsv = cv2.cvtColor(front_camera_image, cv2.COLOR_BGR2HSV)
            
            # Define color range for ring (adjust these values based on your ring color)
            # For orange/red rings typical in drone racing
            lower_color1 = np.array([0, 100, 100])    # Red lower
            upper_color1 = np.array([10, 255, 255])   # Red upper
            lower_color2 = np.array([160, 100, 100])  # Red wrap-around
            upper_color2 = np.array([180, 255, 255])
            
            # Create masks for both color ranges
            mask1 = cv2.inRange(hsv, lower_color1, upper_color1)
            mask2 = cv2.inRange(hsv, lower_color2, upper_color2)
            ring_mask = cv2.bitwise_or(mask1, mask2)
            
            # Noise reduction
            kernel = np.ones((5, 5), np.uint8)
            ring_mask = cv2.morphologyEx(ring_mask, cv2.MORPH_OPEN, kernel)
            ring_mask = cv2.morphologyEx(ring_mask, cv2.MORPH_CLOSE, kernel)
            
            # Find contours
            contours, _ = cv2.findContours(ring_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                return 0.0  # No ring detected
            
            # Find largest contour (assumed to be the ring)
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Filter by size to avoid noise
            contour_area = cv2.contourArea(largest_contour)
            if contour_area < 500:  # Minimum ring area threshold
                return 0.0
            
            # Get bounding rectangle of the ring
            x, y, w, h = cv2.boundingRect(largest_contour)
            
            # Calculate ring center
            ring_center_y = y + h // 2
            
            # Get image center
            image_center_y = front_camera_image.shape[0] // 2
            
            # Calculate vertical offset (normalized)
            vertical_offset = (ring_center_y - image_center_y) / image_center_y
            
            # Apply non-linear response for better control
            # If ring center is above image center (negative offset), drone needs to go up
            # If ring center is below image center (positive offset), drone needs to go down
            adjustment = -vertical_offset  # Invert because if ring is high, drone needs to go up
            
            # Limit adjustment range and apply dead zone for small errors
            if abs(adjustment) < 0.1:  # Dead zone
                return 0.0
                
            return max(-1.0, min(1.0, adjustment * 1.5))  # Apply gain and clamp
            
        except Exception as e:
            self.logger.error(f"Ring detection error: {e}")
            return 0.0

       
def land_callback(foo):
    print('Land client is called')
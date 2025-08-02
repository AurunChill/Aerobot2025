import math
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional, Set
from rclpy.logging import RcutilsLogger
import numpy as np

from aerobot_qr_search.mavros_sensors import LocalPositionSensor, IMU_Sensor
from aerobot_qr_search.mavros_lidar import Lidar


class DoorwayInfo:
    """Information about detected doorway/passage"""
    def __init__(self, center_x: float, center_y: float, width: float, 
                 start_angle: float, end_angle: float):
        self.center_x = center_x
        self.center_y = center_y
        self.width = width
        self.start_angle = start_angle
        self.end_angle = end_angle
        self.approach_x = center_x
        self.approach_y = center_y
        self.qr_number = None
        self.is_visited = False
    
    def __str__(self):
        return f"Doorway at ({self.center_x:.1f}, {self.center_y:.1f}) width={self.width:.1f}m QR={self.qr_number}"


class MapController:
    """Competition mapping and navigation controller"""
    
    def __init__(self, lidar_sensor: Lidar, position_sensor: LocalPositionSensor, 
                 imu_sensor: IMU_Sensor, logger: RcutilsLogger):
        self.lidar = lidar_sensor
        self.position_sensor = position_sensor
        self.imu_sensor = imu_sensor
        self.logger = logger
        
        # Competition parameters
        self.min_doorway_width = 1.1
        self.max_doorway_width = 4.0
        self.gap_detection_threshold = 1.0
        self.min_range_for_gap = 0.8
        self.max_range_for_gap = 25.0
        self.approach_distance = 1.2
        
        # Mission parameters
        self.room_scan_height = 2.2
        self.doorway_pass_height = 2.0
        self.qr_scan_height = 1.5
        self.wall_safety_distance = 1.0  # Безопасное расстояние от стен
        self.zigzag_spacing = 1.0  # Расстояние между линиями зигзага
        
        # Data storage
        self.room_map_points = []
        self.detected_doorways = []
        self.floor_qr_target = None
        self.doorway_sequence = []
        self.home_position = (0.0, 0.0)
        self.is_mission_active = False
        self.room_fully_scanned = False
        
        # NEW: Границы комнаты
        self.room_boundaries = {
            'min_x': None, 'max_x': None,
            'min_y': None, 'max_y': None
        }
        self.room_walls = []  # Список точек стен
        
        self.logger.info("MapController initialized")

    def _transform_to_global_frame(self, lidar_points: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Transform lidar points from local to global coordinates"""
        try:
            drone_pos = self.position_sensor.get_position()
            drone_yaw_ned = self.imu_sensor.get_yaw()
            yaw_rad = math.radians(90.0 - drone_yaw_ned)
            
            cos_yaw = math.cos(yaw_rad)
            sin_yaw = math.sin(yaw_rad)
            
            global_points = []
            for lx, ly in lidar_points:
                global_x = drone_pos.x + (lx * cos_yaw - ly * sin_yaw)
                global_y = drone_pos.y + (lx * sin_yaw + ly * cos_yaw)
                global_points.append((global_x, global_y))
            
            return global_points
        except Exception as e:
            self.logger.error(f"Transform error: {e}")
            return lidar_points

    def _group_ranges_by_distance(self, ranges: List[float], angles: List[float]) -> List[List[Tuple[float, float]]]:
        """Group lidar points by similar distances to detect separate walls/rooms"""
        if not ranges:
            return []
        
        valid_points = [(r, theta) for r, theta in zip(ranges, angles) 
                       if self._is_valid_range(r)]
        valid_points.sort(key=lambda x: x[0])
        
        groups = []
        current_group = [valid_points[0]]
        
        for i in range(1, len(valid_points)):
            prev_dist, _ = valid_points[i-1]
            curr_dist, _ = valid_points[i]
            
            if curr_dist - prev_dist > 2.0:
                group_cartesian = []
                for r, theta in current_group:
                    x = r * math.cos(theta)
                    y = r * math.sin(theta)
                    group_cartesian.append((x, y))
                groups.append(group_cartesian)
                current_group = [valid_points[i]]
            else:
                current_group.append(valid_points[i])
        
        if current_group:
            group_cartesian = []
            for r, theta in current_group:
                x = r * math.cos(theta)
                y = r * math.sin(theta)
                group_cartesian.append((x, y))
            groups.append(group_cartesian)
        
        self.logger.debug(f"Grouped {len(valid_points)} points into {len(groups)} distance groups")
        return groups

    def perform_initial_room_scan(self) -> List[Tuple[float, float, float, float, float]]:
        """
        NEW: Выполнить начальное сканирование комнаты для определения границ
        Возвращает waypoints для полного сканирования комнаты
        """
        waypoints = []
        
        # 1. Взлететь на высоту сканирования
        waypoints.append((0.0, 0.0, self.room_scan_height, 0.0, 2.0))
        
        # 2. Сделать полный оборот на месте для начального сканирования
        # Поворот на 360 градусов с паузами каждые 45 градусов
        for angle in range(0, 360, 45):
            waypoints.append((0.0, 0.0, self.room_scan_height, float(angle), 0.5))
        
        # 3. Вернуться к начальной ориентации
        waypoints.append((0.0, 0.0, self.room_scan_height, 0.0, 1.0))
        
        self.logger.info(f"Generated initial room scan: {len(waypoints)} waypoints")
        return waypoints

    def update_room_boundaries(self):
        """
        NEW: Обновить границы комнаты на основе обнаруженных стен
        """
        if len(self.room_map_points) < 100:
            return
        
        # Фильтруем точки, которые явно являются стенами (не дверными проемами)
        wall_points = []
        for point in self.room_map_points:
            x, y = point
            # Проверяем, не находится ли точка в дверном проеме
            in_doorway = False
            for doorway in self.detected_doorways:
                dist_to_doorway = math.sqrt((x - doorway.center_x)**2 + (y - doorway.center_y)**2)
                if dist_to_doorway < doorway.width / 2 + 0.5:
                    in_doorway = True
                    break
            if not in_doorway:
                wall_points.append(point)
        
        if wall_points:
            xs, ys = zip(*wall_points)
            self.room_boundaries['min_x'] = min(xs)
            self.room_boundaries['max_x'] = max(xs)
            self.room_boundaries['min_y'] = min(ys)
            self.room_boundaries['max_y'] = max(ys)
            self.room_walls = wall_points
            
            self.logger.info(f"Room boundaries updated: X[{self.room_boundaries['min_x']:.1f}, "
                           f"{self.room_boundaries['max_x']:.1f}], Y[{self.room_boundaries['min_y']:.1f}, "
                           f"{self.room_boundaries['max_y']:.1f}]")

    def is_point_safe(self, x: float, y: float) -> bool:
        """
        NEW: Проверить, находится ли точка на безопасном расстоянии от стен
        """
        if not self.room_walls:
            return True
        
        # Проверяем расстояние до ближайшей стены
        min_distance = float('inf')
        for wall_x, wall_y in self.room_walls:
            distance = math.sqrt((x - wall_x)**2 + (y - wall_y)**2)
            min_distance = min(min_distance, distance)
        
        return min_distance >= self.wall_safety_distance

    def generate_adaptive_zigzag_mission(self) -> List[Tuple[float, float, float, float, float]]:
        """
        NEW: Генерировать адаптивный зигзаг на основе реальных границ комнаты
        """
        waypoints = []
        
        # Если границы не определены, используем стандартный паттерн
        if None in self.room_boundaries.values():
            self.logger.warning("Room boundaries not detected, using default pattern")
            return self.generate_zigzag_qr_scan_mission()
        
        # Начинаем на высоте сканирования QR
        waypoints.append((0.0, 0.0, self.qr_scan_height, 0.0, 1.0))
        
        # Вычисляем безопасную область для сканирования
        safe_min_x = self.room_boundaries['min_x'] + self.wall_safety_distance
        safe_max_x = self.room_boundaries['max_x'] - self.wall_safety_distance
        safe_min_y = self.room_boundaries['min_y'] + self.wall_safety_distance
        safe_max_y = self.room_boundaries['max_y'] - self.wall_safety_distance
        
        # Генерируем Y позиции для зигзага
        y_positions = []
        current_y = safe_min_y
        while current_y <= safe_max_y:
            y_positions.append(current_y)
            current_y += self.zigzag_spacing
        
        self.logger.info(f"Adaptive zigzag: {len(y_positions)} lines in area "
                        f"X[{safe_min_x:.1f}, {safe_max_x:.1f}], Y[{safe_min_y:.1f}, {safe_max_y:.1f}]")
        
        # Строим зигзаг
        for i, y in enumerate(y_positions):
            if i % 2 == 0:  # Четные строки: слева направо
                x_start, x_end = safe_min_x, safe_max_x
                x_step = self.zigzag_spacing
            else:  # Нечетные строки: справа налево
                x_start, x_end = safe_max_x, safe_min_x
                x_step = -self.zigzag_spacing
            
            # Генерируем точки вдоль линии
            current_x = x_start
            while (x_step > 0 and current_x <= x_end) or (x_step < 0 and current_x >= x_end):
                # Проверяем безопасность точки
                if self.is_point_safe(current_x, y):
                    waypoints.append((current_x, y, self.qr_scan_height, 0.0, 1.0))
                else:
                    self.logger.debug(f"Skipping unsafe point ({current_x:.1f}, {y:.1f})")
                current_x += x_step
        
        # Возвращаемся на операционную высоту
        waypoints.append((0.0, 0.0, self.room_scan_height, 0.0, 1.0))
        
        self.logger.info(f"Generated adaptive zigzag: {len(waypoints)} waypoints")
        return waypoints

    def _detect_current_room_boundaries(self, ranges: List[float], angles: List[float]) -> Tuple[List[Tuple[float, float]], float]:
        """Detect room boundaries using distance grouping"""
        distance_groups = self._group_ranges_by_distance(ranges, angles)
        
        if not distance_groups:
            return [], 6.0
        
        current_room_walls = max(distance_groups, key=len)
        
        if len(current_room_walls) < 10:
            return current_room_walls, 6.0
        
        dynamic_radius = self._calculate_dynamic_room_radius(current_room_walls)
        
        self.logger.debug(f"Detected current room: {len(current_room_walls)} wall points, radius: {dynamic_radius:.1f}m")
        return current_room_walls, dynamic_radius

    def _calculate_dynamic_room_radius(self, room_walls: List[Tuple[float, float]]) -> float:
        """Calculate dynamic room detection radius based on actual wall positions"""
        if len(room_walls) < 3:
            return 6.0
        
        center_x = sum(x for x, y in room_walls) / len(room_walls)
        center_y = sum(y for x, y in room_walls) / len(room_walls)
        
        max_distance = max(
            math.sqrt((x - center_x)**2 + (y - center_y)**2)
            for x, y in room_walls
        )
        
        dynamic_radius = max_distance * 1.5
        dynamic_radius = max(3.0, min(dynamic_radius, 20.0))
        
        self.logger.debug(f"Dynamic room radius: {dynamic_radius:.1f}m")
        return dynamic_radius

    def detect_doorways(self) -> List[DoorwayInfo]:
        """Detect doorways using range discontinuity method"""
        ranges = self.lidar.get_ranges()
        angles = self.lidar.get_angles()
        room_walls, max_range = self._detect_current_room_boundaries(ranges, angles)
        if not room_walls:
            return []
        doorways = []
        i = 0
        while i < len(ranges) - 1:
            current_range = ranges[i]
            if not self._is_valid_range(current_range) or current_range > max_range:
                i += 1
                continue
            gap_start_idx = self._find_gap_start(ranges, i, max_range)
            if gap_start_idx is None:
                i += 1
                continue
            gap_end_idx = self._find_gap_end(ranges, gap_start_idx)
            if gap_end_idx is None:
                i = gap_start_idx + 5
                continue
            doorway = self._calculate_doorway_properties(gap_start_idx, gap_end_idx, ranges, angles)
            if doorway and self._is_valid_doorway_location(doorway, max_range):
                doorways.append(doorway)
                self.logger.info(f"Doorway detected: {doorway}")
            i = gap_end_idx + 1
        return doorways

    def _find_gap_start(self, ranges: List[float], start_idx: int, max_range: float) -> Optional[int]:
        """Find start of gap (range discontinuity)"""
        current_range = ranges[start_idx]
        for j in range(start_idx + 1, min(start_idx + 25, len(ranges))):
            next_range = ranges[j]
            if (self._is_valid_range(next_range) and next_range <= max_range and 
                (next_range - current_range) > self.gap_detection_threshold):
                return start_idx
        return None

    def _find_gap_end(self, ranges: List[float], start_idx: int) -> Optional[int]:
        """Find end of gap (return to wall)"""
        max_gap_range = ranges[start_idx]
        for k in range(start_idx + 3, min(start_idx + 60, len(ranges))):
            end_range = ranges[k]
            if not self._is_valid_range(end_range):
                continue
            
            max_gap_range = max(max_gap_range, end_range)
            if (max_gap_range - end_range) > self.gap_detection_threshold:
                return k
        return None

    def _calculate_doorway_properties(self, start_idx: int, end_idx: int, 
                                    ranges: List[float], angles: List[float]) -> Optional[DoorwayInfo]:
        """Calculate doorway center, width and approach point"""
        try:
            start_angle, end_angle = angles[start_idx], angles[end_idx]
            start_range, end_range = ranges[start_idx], ranges[end_idx]
            
            center_angle = (start_angle + end_angle) / 2.0
            center_range = (start_range + end_range) / 2.0
            
            center_x_local = center_range * math.cos(center_angle)
            center_y_local = center_range * math.sin(center_angle)
            
            start_x = start_range * math.cos(start_angle)
            start_y = start_range * math.sin(start_angle)
            end_x = end_range * math.cos(end_angle)
            end_y = end_range * math.sin(end_angle)
            
            width = math.sqrt((end_x - start_x)**2 + (end_y - start_y)**2)
            
            global_points = self._transform_to_global_frame([(center_x_local, center_y_local)])
            if global_points:
                center_x_global, center_y_global = global_points[0]
                doorway = DoorwayInfo(center_x_global, center_y_global, width, start_angle, end_angle)
                self._calculate_approach_point(doorway)
                return doorway
        except Exception as e:
            self.logger.error(f"Doorway calculation error: {e}")
        return None

    def _calculate_approach_point(self, doorway: DoorwayInfo):
        """Calculate approach point for doorway"""
        try:
            drone_pos = self.position_sensor.get_position()
            to_drone_x = drone_pos.x - doorway.center_x
            to_drone_y = drone_pos.y - doorway.center_y
            to_drone_len = math.sqrt(to_drone_x**2 + to_drone_y**2)
            
            if to_drone_len > 0:
                doorway.approach_x = doorway.center_x + (to_drone_x / to_drone_len) * self.approach_distance
                doorway.approach_y = doorway.center_y + (to_drone_y / to_drone_len) * self.approach_distance
        except Exception as e:
            self.logger.debug(f"Approach point error: {e}")

    def _is_valid_doorway_location(self, doorway: DoorwayInfo, max_room_range: float) -> bool:
        """Check if doorway is valid with dynamic distance limits"""
        try:
            drone_pos = self.position_sensor.get_position()
            distance = math.sqrt((doorway.center_x - drone_pos.x)**2 + (doorway.center_y - drone_pos.y)**2)
            max_distance = max_room_range * 1.5
            return (1.5 < distance < max_distance and 
                   self.min_doorway_width <= doorway.width <= self.max_doorway_width)
        except Exception:
            return False

    def _is_valid_range(self, range_val: float) -> bool:
        """Check if range value is valid"""
        return math.isfinite(range_val) and self.min_range_for_gap <= range_val <= self.max_range_for_gap

    def _is_drone_at_scanning_height(self) -> bool:
        """Check if drone is at proper height for doorway scanning"""
        try:
            drone_pos = self.position_sensor.get_position()
            min_scanning_height = 1.8
            
            if drone_pos.z >= min_scanning_height:
                if not hasattr(self, '_scanning_height_reached'):
                    self._scanning_height_reached = True
                    self.logger.info(f"Drone reached scanning height {drone_pos.z:.1f}m - starting doorway detection")
                return True
            else:
                return False
        except Exception as e:
            self.logger.error(f"Height check error: {e}")
            return False

    def update_room_map(self):
        """Update room map with current lidar data"""
        try:
            local_points = self.lidar.get_cartesian_points()
            global_points = self._transform_to_global_frame(local_points)
            self.room_map_points.extend(global_points)
            
            # Обновляем границы комнаты
            self.update_room_boundaries()
            
            if not self.room_fully_scanned and self._is_drone_at_scanning_height():
                self._scan_for_doorways()
                
        except Exception as e:
            self.logger.error(f"Room map update error: {e}")

    def enable_doorway_scanning(self):
        """Enable doorway scanning manually"""
        if not hasattr(self, '_scanning_height_reached'):
            self._scanning_height_reached = True
            self.logger.info("Doorway scanning manually enabled")

    def _scan_for_doorways(self):
        """Scan for doorways only during initial mapping"""
        if not hasattr(self, '_scanning_height_reached') or not self._scanning_height_reached:
            return
        new_doorways = self.detect_doorways()
        for new_doorway in new_doorways:
            is_duplicate = any(
                math.sqrt((new_doorway.center_x - existing.center_x)**2 + 
                         (new_doorway.center_y - existing.center_y)**2) < 0.6
                for existing in self.detected_doorways
            )
            if not is_duplicate:
                self.detected_doorways.append(new_doorway)
                self.logger.info(f"New doorway: {new_doorway}")
        if len(self.detected_doorways) >= 2 or len(self.room_map_points) > 5000:
            self.room_fully_scanned = True
            self.logger.info(f"Room fully scanned: {len(self.detected_doorways)} doorways found")

    def set_floor_qr_target(self, target: int):
        self.floor_qr_target = target
        self.logger.info(f"QR target set: #{target}")

    def find_doorway_by_number(self, number: int) -> Optional[DoorwayInfo]:
        return next((d for d in self.detected_doorways if d.qr_number == number), None)

    def mark_doorway_visited(self, number: int):
        doorway = self.find_doorway_by_number(number)
        if doorway:
            doorway.is_visited = True
            self.doorway_sequence.append(number)

    def generate_zigzag_qr_scan_mission(self) -> List[Tuple[float, float, float, float, float]]:
        """
        DEPRECATED: Старый метод с фиксированными координатами
        Используйте generate_adaptive_zigzag_mission вместо этого
        """
        self.logger.warning("Using deprecated fixed zigzag pattern. Consider using adaptive pattern.")
        waypoints = []
        
        waypoints.append((0.0, 0.0, self.qr_scan_height, 0.0, 1.0))
        self.update_room_map()
        
        y_positions = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]
        
        for i, y in enumerate(y_positions):
            if i % 2 == 0:
                x_positions = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]
            else:
                x_positions = [2.5, 1.5, 0.5, -0.5, -1.5, -2.5]
            
            for x in x_positions:
                waypoints.append((x, y, self.qr_scan_height, 0.0, 1.5))
        
        waypoints.append((0.0, 0.0, self.room_scan_height, 0.0, 1.0))
        
        self.logger.info(f"Generated fixed zigzag QR scan: {len(waypoints)} waypoints")
        return waypoints

    def generate_doorway_inspection_mission(self) -> List[Tuple[float, float, float, float, float]]:
        """Generate waypoints for doorway inspection"""
        waypoints = []
        
        if not self.detected_doorways:
            self.logger.info("No doorways to inspect")
            return waypoints
        
        for i, doorway in enumerate(self.detected_doorways):
            waypoints.append((doorway.approach_x, doorway.approach_y, 
                            self.doorway_pass_height, 0.0, 1.0))
            waypoints.append((doorway.center_x, doorway.center_y, 
                            self.doorway_pass_height, 0.0, 3.0))
            
            self.logger.info(f"Added inspection waypoints for doorway {i+1}")
        
        return waypoints

    def generate_complete_competition_mission(self) -> List[Tuple[float, float, float, float, float]]:
        """
        NEW: Генерировать полную миссию с начальным сканированием комнаты
        """
        waypoints = []
        
        # Phase 0: NEW - Начальное сканирование комнаты для определения границ
        initial_scan = self.perform_initial_room_scan()
        waypoints.extend(initial_scan)
        
        # Phase 1: Адаптивный зигзаг для поиска QR кодов
        # Используем адаптивный метод, если границы определены
        if None not in self.room_boundaries.values():
            qr_scan = self.generate_adaptive_zigzag_mission()
        else:
            # Fallback на старый метод, если границы не определились
            qr_scan = self.generate_zigzag_qr_scan_mission()
        waypoints.extend(qr_scan)
        
        # Phase 2: Инспекция дверных проемов
        doorway_inspection = self.generate_doorway_inspection_mission()
        waypoints.extend(doorway_inspection)
        
        # Phase 3: Возврат домой
        waypoints.extend([
            (0.0, 0.0, self.room_scan_height, 0.0, 2.0),
            (0.0, 0.0, 0.5, 0.0, 2.0),
            (0.0, 0.0, 0.0, 0.0, 0.0)
        ])
        
        self.is_mission_active = True
        self.logger.info(f"Complete mission generated: {len(waypoints)} waypoints")
        return waypoints

    def get_next_mission_phase(self) -> Optional[List[Tuple[float, float, float, float, float]]]:
        """Get next mission phase based on current state"""
        if self.floor_qr_target and self.floor_qr_target not in self.doorway_sequence:
            doorway = self.find_doorway_by_number(self.floor_qr_target)
            if doorway:
                return [
                    (doorway.approach_x, doorway.approach_y, self.doorway_pass_height, 0.0, 1.0),
                    (doorway.center_x, doorway.center_y, self.doorway_pass_height, 0.0, 2.0),
                    (doorway.center_x + (doorway.center_x - doorway.approach_x) * 0.8,
                     doorway.center_y + (doorway.center_y - doorway.approach_y) * 0.8,
                     self.doorway_pass_height, 0.0, 1.0)
                ]
        
        if self.doorway_sequence:
            return [(0.0, 0.0, 2.0, 0.0, 2.0), (0.0, 0.0, 0.0, 0.0, 0.0)]
        
        return None

    def start_mission(self):
        self.is_mission_active = True
        self.detected_doorways.clear()
        self.room_map_points.clear()
        self.doorway_sequence.clear()
        self.floor_qr_target = None
        self.room_fully_scanned = False
        
        # Сбрасываем границы комнаты
        self.room_boundaries = {
            'min_x': None, 'max_x': None,
            'min_y': None, 'max_y': None
        }
        self.room_walls = []
        
        if hasattr(self, '_scanning_height_reached'):
            delattr(self, '_scanning_height_reached')
            self.logger.info("Reset scanning height flag for new mission")

    def stop_mission(self):
        self.is_mission_active = False

    def get_mission_progress(self) -> dict:
        return {
            'active': self.is_mission_active,
            'doorways_detected': len(self.detected_doorways),
            'map_points': len(self.room_map_points),
            'floor_target': self.floor_qr_target,
            'doorway_sequence': self.doorway_sequence.copy(),
            'room_fully_scanned': self.room_fully_scanned,
            'room_boundaries': self.room_boundaries.copy()
        }

    def visualize_competition_map(self):
        """Visualize current map state with room boundaries"""
        if not hasattr(self, 'fig_comp'):
            plt.ion()
            self.fig_comp, self.ax_comp = plt.subplots(figsize=(10, 8))
        
        self.ax_comp.clear()
        
        # Plot map points
        if self.room_map_points:
            map_x, map_y = zip(*self.room_map_points)
            self.ax_comp.scatter(map_x, map_y, c='lightblue', s=0.5, alpha=0.4)
        
        # NEW: Визуализация границ комнаты
        if None not in self.room_boundaries.values():
            # Рисуем прямоугольник границ
            from matplotlib.patches import Rectangle
            rect = Rectangle(
                (self.room_boundaries['min_x'], self.room_boundaries['min_y']),
                self.room_boundaries['max_x'] - self.room_boundaries['min_x'],
                self.room_boundaries['max_y'] - self.room_boundaries['min_y'],
                linewidth=2, edgecolor='red', facecolor='none', linestyle='--'
            )
            self.ax_comp.add_patch(rect)
            
            # Рисуем безопасную зону
            safe_rect = Rectangle(
                (self.room_boundaries['min_x'] + self.wall_safety_distance, 
                 self.room_boundaries['min_y'] + self.wall_safety_distance),
                (self.room_boundaries['max_x'] - self.room_boundaries['min_x'] - 2*self.wall_safety_distance),
                (self.room_boundaries['max_y'] - self.room_boundaries['min_y'] - 2*self.wall_safety_distance),
                linewidth=1, edgecolor='green', facecolor='none', linestyle=':'
            )
            self.ax_comp.add_patch(safe_rect)
        
        # Plot doorways
        for i, doorway in enumerate(self.detected_doorways):
            color = 'green' if doorway.is_visited else 'red'
            marker = 'X' if doorway.qr_number == self.floor_qr_target else 'o'
            
            self.ax_comp.scatter(doorway.center_x, doorway.center_y, c=color, s=100, 
                               marker=marker, edgecolors='black')
            self.ax_comp.scatter(doorway.approach_x, doorway.approach_y, c='orange', s=30)
            
            info = f'D{i+1}\n{doorway.width:.1f}m'
            if doorway.qr_number:
                info += f'\nQR:{doorway.qr_number}'
            
            self.ax_comp.text(doorway.center_x + 0.3, doorway.center_y + 0.3, info, fontsize=8)
        
        # Plot drone
        try:
            pos = self.position_sensor.get_position()
            self.ax_comp.scatter(pos.x, pos.y, c='blue', s=200, marker='^')
        except:
            pass
        
        # Dynamic axis limits
        if self.room_map_points:
            map_x, map_y = zip(*self.room_map_points)
            x_range = max(map_x) - min(map_x)
            y_range = max(map_y) - min(map_y)
            center_x = (max(map_x) + min(map_x)) / 2
            center_y = (max(map_y) + min(map_y)) / 2
            
            buffer = max(x_range, y_range) * 0.6
            self.ax_comp.set_xlim(center_x - buffer, center_x + buffer)
            self.ax_comp.set_ylim(center_y - buffer, center_y + buffer)
        else:
            self.ax_comp.set_xlim(-8, 8)
            self.ax_comp.set_ylim(-8, 8)
        
        self.ax_comp.set_aspect('equal')
        self.ax_comp.grid(True, alpha=0.3)
        
        status = "FULLY SCANNED" if self.room_fully_scanned else "SCANNING"
        bounds_info = ""
        if None not in self.room_boundaries.values():
            bounds_info = f" | Room: {self.room_boundaries['max_x']-self.room_boundaries['min_x']:.1f}x{self.room_boundaries['max_y']-self.room_boundaries['min_y']:.1f}m"
        
        self.ax_comp.set_title(f'Map: {len(self.detected_doorways)} doorways | {status}{bounds_info}')
        plt.pause(0.01)
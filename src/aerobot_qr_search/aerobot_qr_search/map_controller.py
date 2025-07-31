import math
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional
from rclpy.logging import RcutilsLogger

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
        self.approach_x = center_x  # Will be calculated
        self.approach_y = center_y  # Will be calculated
        self.qr_number = None       # QR code number above doorway (if detected)
        self.is_visited = False     # Track if we've been through this doorway
    
    def __str__(self):
        return f"Doorway at ({self.center_x:.1f}, {self.center_y:.1f}) width={self.width:.1f}m QR={self.qr_number}"


class MapController:
    """
    Competition mapping and navigation controller
    Coordinates lidar, positioning, and IMU sensors for autonomous navigation
    """
    
    def __init__(self, 
                 lidar_sensor: Lidar, position_sensor: LocalPositionSensor, 
                 imu_sensor: IMU_Sensor, logger: RcutilsLogger):
        """
        Initialize MapController with required sensors
        
        Args:
            lidar_sensor: Lidar sensor for environment scanning
            position_sensor: GPS/position sensor for drone location
            imu_sensor: IMU sensor for drone orientation
            node: ROS2 node for logging
        """
        self.lidar = lidar_sensor
        self.position_sensor = position_sensor
        self.imu_sensor = imu_sensor
        self.logger = logger
        
        # Competition-specific parameters based on requirements
        self.min_doorway_width = 1.1         # Minimum doorway width (from requirements)
        self.max_doorway_width = 4.0         # Maximum realistic doorway width
        self.wall_height = 2.75              # Average wall height (2.5-3m)
        self.qr_code_size = 0.25             # QR code size 25cm x 25cm
        
        # Gap detection parameters (tuned for competition)
        self.gap_detection_threshold = 1.5    # Minimum range jump to detect gap
        self.min_range_for_gap = 0.8         # Minimum range to consider valid
        self.max_range_for_gap = 12.0        # Maximum range to consider valid
        self.approach_distance = 1.2         # Distance from doorway for approach waypoint
        
        # Mission parameters optimized for speed
        self.room_scan_height = 2.2          # Height for room scanning (below wall height)
        self.doorway_pass_height = 2.0       # Height for passing through doorways
        self.qr_scan_height = 0.5            # Height for scanning floor QR codes
        self.fast_scan_speed = 2.0           # Fast movement between waypoints
        
        # Accumulated mapping data
        self.room_map_points = []            # List of (x, y) points in global frame
        self.detected_doorways = []          # List of DoorwayInfo objects
        self.current_room_scanned = False    # Flag if current room is fully scanned
        self.mission_sequence = []           # Generated mission waypoints
        
        # Competition state tracking
        self.floor_qr_target = None          # Target doorway number from floor QR
        self.doorway_sequence = []           # Sequence of doorway numbers visited
        self.home_position = (0.0, 0.0)     # Landing platform position
        self.is_mission_active = False       # Mission state flag
        
        self.logger.info("MapController initialized with competition navigation capabilities")

    # ===============================
    # COORDINATE TRANSFORMATION  
    # ===============================
    
    def _transform_to_global_frame(self, lidar_points: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Transform lidar points from local sensor frame to global coordinate frame"""
        try:
            # Get current drone position and orientation
            drone_pos = self.position_sensor.get_position()
            drone_yaw_ned = self.imu_sensor.get_yaw()  # In NED system (degrees)
            
            # Convert NED yaw to standard mathematical angle (radians)
            # NED: 0° = North, 90° = East
            # Math: 0° = East, 90° = North  
            yaw_rad = math.radians(90.0 - drone_yaw_ned)
            
            cos_yaw = math.cos(yaw_rad)
            sin_yaw = math.sin(yaw_rad)
            
            global_points = []
            for lx, ly in lidar_points:
                # Rotate lidar point by drone yaw and translate by drone position
                global_x = drone_pos.x + (lx * cos_yaw - ly * sin_yaw)
                global_y = drone_pos.y + (lx * sin_yaw + ly * cos_yaw)
                global_points.append((global_x, global_y))
            
            return global_points
            
        except Exception as e:
            self.logger.error(f"Error in coordinate transformation: {e}")
            return lidar_points

    # ===============================
    # DOORWAY DETECTION (Competition Optimized)
    # ===============================
    
    def detect_doorways(self) -> List[DoorwayInfo]:
        """
        Detect doorways ONLY in current room, not in adjacent rooms
        Enhanced algorithm with room boundary detection
        """
        try:
            ranges = self.lidar.get_ranges()
            angles = self.lidar.get_angles()
        except Exception as e:
            self.logger.error(f"Error getting lidar data: {e}")
            return []
        
        if not ranges or len(ranges) < 10:
            return []
        
        # НОВОЕ: Определяем границы текущей комнаты
        current_room_walls = self._detect_current_room_boundaries(ranges, angles)
        if not current_room_walls:
            return []
        
        doorways = []
        max_room_detection_range = 6.0  # Максимальный радиус поиска
        i = 0
        
        while i < len(ranges) - 1:
            current_range = ranges[i]
            
            # Skip invalid ranges
            if not self._is_valid_range(current_range):
                i += 1
                continue
            
            # НОВОЕ: Пропускаем точки, которые слишком далеко (другие комнаты)
            if current_range > max_room_detection_range:
                i += 1
                continue
                
            # Look for gap start (significant range increase)
            gap_start_idx = None
            for j in range(i + 1, min(i + 25, len(ranges))):
                if j >= len(ranges):
                    break
                    
                next_range = ranges[j]
                if not self._is_valid_range(next_range):
                    continue
                
                # Check for range discontinuity indicating wall edge
                range_diff = next_range - current_range
                if range_diff > self.gap_detection_threshold:
                    gap_start_idx = i
                    break
            
            if gap_start_idx is None:
                i += 1
                continue
            
            # Look for gap end
            gap_end_idx = None
            max_gap_range = ranges[gap_start_idx]
            
            for k in range(gap_start_idx + 3, min(gap_start_idx + 60, len(ranges))):
                if k >= len(ranges):
                    break
                    
                end_range = ranges[k]
                if not self._is_valid_range(end_range):
                    continue
                
                max_gap_range = max(max_gap_range, end_range)
                
                # Check if we hit another wall (gap end)
                range_diff = max_gap_range - end_range
                if range_diff > self.gap_detection_threshold:
                    gap_end_idx = k
                    break
            
            if gap_end_idx is None:
                i = gap_start_idx + 5
                continue
            
            # Calculate doorway properties
            doorway_info = self._calculate_doorway_properties(gap_start_idx, gap_end_idx, ranges, angles)
            
            # НОВОЕ: Проверяем что проем в текущей комнате
            if doorway_info and self._is_doorway_in_current_room(doorway_info, current_room_walls):
                doorways.append(doorway_info)
                self.logger.info(f"Doorway detected in current room: {doorway_info}")
            
            i = gap_end_idx + 1
        
        return doorways
    
    def _calculate_doorway_properties(self, start_idx: int, end_idx: int, 
                                    ranges: List[float], angles: List[float]) -> Optional[DoorwayInfo]:
        """Calculate doorway center, width and approach point"""
        try:
            start_angle = angles[start_idx]
            end_angle = angles[end_idx]
            start_range = ranges[start_idx]
            end_range = ranges[end_idx]
            
            # Calculate doorway center
            center_angle = (start_angle + end_angle) / 2.0
            center_range = (start_range + end_range) / 2.0
            
            # Convert to Cartesian (lidar local frame)
            center_x_local = center_range * math.cos(center_angle)
            center_y_local = center_range * math.sin(center_angle)
            
            # Calculate doorway width using wall endpoints
            start_x = start_range * math.cos(start_angle)
            start_y = start_range * math.sin(start_angle)
            end_x = end_range * math.cos(end_angle)
            end_y = end_range * math.sin(end_angle)
            
            doorway_width = math.sqrt((end_x - start_x)**2 + (end_y - start_y)**2)
            
            # Transform to global coordinates
            global_points = self._transform_to_global_frame([(center_x_local, center_y_local)])
            if global_points:
                center_x_global, center_y_global = global_points[0]
            else:
                center_x_global, center_y_global = center_x_local, center_y_local
            
            doorway = DoorwayInfo(center_x_global, center_y_global, doorway_width, start_angle, end_angle)
            
            # Calculate approach point (approach from inside the room)
            self._calculate_approach_point(doorway)
            
            return doorway
            
        except Exception as e:
            self.logger.error(f"Error calculating doorway properties: {e}")
            return None
    
    def _calculate_approach_point(self, doorway: DoorwayInfo):
        """Calculate optimal approach point for doorway passage"""
        try:
            drone_pos = self.position_sensor.get_position()
            
            # Vector from doorway to drone (approach from inside room)
            to_drone_x = drone_pos.x - doorway.center_x
            to_drone_y = drone_pos.y - doorway.center_y
            to_drone_len = math.sqrt(to_drone_x**2 + to_drone_y**2)
            
            if to_drone_len > 0:
                # Approach point is 1.2m away from doorway toward drone position
                doorway.approach_x = doorway.center_x + (to_drone_x / to_drone_len) * self.approach_distance
                doorway.approach_y = doorway.center_y + (to_drone_y / to_drone_len) * self.approach_distance
            
        except Exception as e:
            self.logger.debug(f"Could not calculate approach point: {e}")

    def _detect_current_room_boundaries(self, ranges: List[float], angles: List[float]) -> List[Tuple[float, float]]:
        """
        Detect boundaries of current room to limit doorway search
        Returns list of wall points that form current room
        """
        try:
            # Параметры для определения комнаты
            max_room_detection_range = 6.0  # Максимальный радиус поиска стен комнаты
            
            room_walls = []
            
            for i, (r, theta) in enumerate(zip(ranges, angles)):
                # Берем только близкие точки (стены текущей комнаты)
                if self._is_valid_range(r) and r <= max_room_detection_range:
                    x = r * math.cos(theta)
                    y = r * math.sin(theta)
                    room_walls.append((x, y))
            
            # Фильтруем выбросы - оставляем только плотные группы точек
            if len(room_walls) > 10:
                return self._filter_wall_points(room_walls)
            
            return room_walls
            
        except Exception as e:
            self.logger.error(f"Error detecting room boundaries: {e}")
            return []
        
    def _filter_wall_points(self, wall_points: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Filter wall points to remove outliers from adjacent rooms"""
        if len(wall_points) < 5:
            return wall_points
        
        # Простая фильтрация по плотности
        filtered_points = []
        
        for point in wall_points:
            x, y = point
            # Считаем соседей в радиусе 1 метра
            neighbors = 0
            for other_point in wall_points:
                ox, oy = other_point
                if math.sqrt((x - ox)**2 + (y - oy)**2) < 1.0:
                    neighbors += 1
            
            # Оставляем точки, которые имеют достаточно соседей
            if neighbors >= 3:  # Минимум 3 соседа (включая саму точку)
                filtered_points.append(point)
        
        return filtered_points
    
    def _is_doorway_in_current_room(self, doorway: DoorwayInfo, room_walls: List[Tuple[float, float]]) -> bool:
        """
        Check if doorway belongs to current room, not adjacent room
        """
        try:
            drone_pos = self.position_sensor.get_position()
            
            # Расстояние от дрона до проема
            distance_to_doorway = math.sqrt((doorway.center_x - drone_pos.x)**2 + 
                                        (doorway.center_y - drone_pos.y)**2)
            
            # КРИТЕРИЙ 1: Проем не должен быть слишком далеко
            if distance_to_doorway > 8.0:  # Максимум 8 метров
                self.logger.debug(f"Doorway too far: {distance_to_doorway:.1f}m")
                return False
            
            # КРИТЕРИЙ 2: Проем не должен быть слишком близко (возможно, это артефакт)
            if distance_to_doorway < 1.5:
                self.logger.debug(f"Doorway too close: {distance_to_doorway:.1f}m")
                return False
            
            # КРИТЕРИЙ 3: Проем должен быть в направлении стен текущей комнаты
            if room_walls:
                # Находим ближайшую стену к проему
                min_wall_distance = float('inf')
                for wall_x, wall_y in room_walls:
                    # Преобразуем координаты стены в глобальные
                    global_walls = self._transform_to_global_frame([(wall_x, wall_y)])
                    if global_walls:
                        gwall_x, gwall_y = global_walls[0]
                        wall_distance = math.sqrt((doorway.center_x - gwall_x)**2 + 
                                                (doorway.center_y - gwall_y)**2)
                        min_wall_distance = min(min_wall_distance, wall_distance)
                
                # Проем должен быть рядом со стеной (в пределах 3 метров)
                if min_wall_distance > 3.0:
                    self.logger.debug(f"Doorway not near room walls: {min_wall_distance:.1f}m")
                    return False
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error checking doorway location: {e}")
            return False
    
    def _is_valid_range(self, range_val: float) -> bool:
        """Check if range value is valid for doorway detection"""
        return (math.isfinite(range_val) and 
                self.min_range_for_gap <= range_val <= self.max_range_for_gap)
    
    def _is_valid_doorway(self, doorway: DoorwayInfo) -> bool:
        """Check if detected gap meets competition criteria for doorway"""
        return (self.min_doorway_width <= doorway.width <= self.max_doorway_width)

    # ===============================
    # ROOM MAPPING & MISSION LOGIC
    # ===============================
    def update_room_map(self):
        """Enhanced room mapping with current room focus"""
        try:
            # Get current lidar points and transform to global frame
            local_points = self.lidar.get_cartesian_points()
            
            # НОВОЕ: Фильтруем точки - берем только из текущей комнаты
            filtered_local_points = []
            for x, y in local_points:
                distance = math.sqrt(x**2 + y**2)
                # Ограничиваем радиус карты текущей комнатой
                if distance <= 8.0:  # Максимум 8 метров от дрона
                    filtered_local_points.append((x, y))
            
            global_points = self._transform_to_global_frame(filtered_local_points)
            
            # Add to room map with intelligent limiting
            self.room_map_points.extend(global_points)
            
            # Более агрессивная очистка карты
            if len(self.room_map_points) > 4000:
                self.room_map_points = self.room_map_points[-3000:]
                self.logger.debug("Room map cleaned - keeping recent 3000 points")
            
            # Scan for doorways less frequently and only in current room
            if not hasattr(self, '_doorway_scan_counter'):
                self._doorway_scan_counter = 0
            
            self._doorway_scan_counter += 1
            
            # Сканируем проемы только каждые 30 циклов (1.5 секунды при 20Hz)
            if self._doorway_scan_counter % 30 == 0:
                new_doorways = self.detect_doorways()
                
                # Улучшенная проверка дублей с более строгими критериями
                for new_doorway in new_doorways:
                    is_duplicate = False
                    
                    for existing_doorway in self.detected_doorways:
                        distance = math.sqrt((new_doorway.center_x - existing_doorway.center_x)**2 + 
                                        (new_doorway.center_y - existing_doorway.center_y)**2)
                        
                        # СТРОЖЕ: дубль если расстояние меньше 60см
                        if distance < 0.6:
                            is_duplicate = True
                            # Слегка уточняем позицию
                            existing_doorway.center_x = (existing_doorway.center_x * 0.7 + new_doorway.center_x * 0.3)
                            existing_doorway.center_y = (existing_doorway.center_y * 0.7 + new_doorway.center_y * 0.3)
                            self._calculate_approach_point(existing_doorway)
                            break
                    
                    if not is_duplicate:
                        self.detected_doorways.append(new_doorway)
                        self.logger.info(f"New unique doorway in current room: {new_doorway}")
            
            # Очистка каждые 150 циклов (7.5 секунд)
            if self._doorway_scan_counter % 150 == 0:
                self._clean_invalid_doorways()
                
        except Exception as e:
            self.logger.error(f"Error updating room map: {e}")

    def _clean_invalid_doorways(self):
        """Remove doorways that are too close to current drone position (probably walls)"""
        try:
            drone_pos = self.position_sensor.get_position()
            valid_doorways = []
            
            for doorway in self.detected_doorways:
                # Удаляем проемы, которые слишком близко к дрону (возможно, это стены)
                distance_to_drone = math.sqrt((doorway.center_x - drone_pos.x)**2 + 
                                            (doorway.center_y - drone_pos.y)**2)
                
                # Проем должен быть минимум в 1.5м от дрона и иметь разумную ширину
                if distance_to_drone > 1.5 and 1.0 <= doorway.width <= 5.0:
                    valid_doorways.append(doorway)
                else:
                    self.logger.debug(f"Removed invalid doorway: distance={distance_to_drone:.1f}m, width={doorway.width:.1f}m")
            
            if len(valid_doorways) < len(self.detected_doorways):
                self.detected_doorways = valid_doorways
                self.logger.info(f"Cleaned doorways: {len(self.detected_doorways)} valid doorways remaining")
                
        except Exception as e:
            self.logger.error(f"Error cleaning doorways: {e}")
    
    def find_doorway_by_number(self, doorway_number: int) -> Optional[DoorwayInfo]:
        """Find doorway by QR code number"""
        for doorway in self.detected_doorways:
            if doorway.qr_number == doorway_number:
                return doorway
        return None
    
    def set_floor_qr_target(self, target_doorway_number: int):
        """Set target doorway number from floor QR code"""
        self.floor_qr_target = target_doorway_number
        self.logger.info(f"Floor QR target set: doorway #{target_doorway_number}")
    
    def mark_doorway_visited(self, doorway_number: int):
        """Mark doorway as visited and add to sequence"""
        doorway = self.find_doorway_by_number(doorway_number)
        if doorway:
            doorway.is_visited = True
            self.doorway_sequence.append(doorway_number)
            self.logger.info(f"Doorway #{doorway_number} visited. Sequence: {self.doorway_sequence}")
    
    def assign_qr_number_to_doorway(self, doorway_index: int, qr_number: int):
        """Assign QR code number to detected doorway"""
        if 0 <= doorway_index < len(self.detected_doorways):
            self.detected_doorways[doorway_index].qr_number = qr_number
            self.logger.info(f"Assigned QR #{qr_number} to doorway {doorway_index + 1}")
    
    def get_unvisited_doorways(self) -> List[DoorwayInfo]:
        """Get list of unvisited doorways"""
        return [d for d in self.detected_doorways if not d.is_visited]
    
    def get_doorway_count(self) -> int:
        """Get total number of detected doorways"""
        return len(self.detected_doorways)

    # ===============================
    # MISSION WAYPOINT GENERATION
    # ===============================
    
    def generate_room_scan_mission(self, scan_height: float = None) -> List[Tuple[float, float, float, float, float]]:
        """
        Generate fast room scanning mission to detect all doorways
        Optimized for competition speed requirements
        """
        if scan_height is None:
            scan_height = self.room_scan_height
            
        waypoints = []
        
        # Fast takeoff to scanning height
        waypoints.append((0.0, 0.0, scan_height, 0.0, 1.0))
        
        # Efficient room scanning pattern (square spiral)
        scan_positions = [
            (3.0, 0.0),   # East
            (3.0, 3.0),   # Northeast  
            (0.0, 3.0),   # North
            (-3.0, 3.0),  # Northwest
            (-3.0, 0.0),  # West
            (-3.0, -3.0), # Southwest
            (0.0, -3.0),  # South
            (3.0, -3.0),  # Southeast
        ]
        
        for i, (x, y) in enumerate(scan_positions):
            # Face towards center while scanning
            yaw_to_center = math.degrees(math.atan2(-y, -x)) if (x != 0 or y != 0) else 0
            hold_time = 2.0  # Quick scan at each position
            
            waypoints.append((x, y, scan_height, yaw_to_center, hold_time))
        
        # Return to center
        waypoints.append((0.0, 0.0, scan_height, 0.0, 1.0))
        
        self.logger.info(f"Generated room scan mission: {len(waypoints)} waypoints")
        return waypoints
    
    def generate_floor_qr_scan_mission(self) -> List[Tuple[float, float, float, float, float]]:
        """Generate mission to scan floor QR codes at low altitude"""
        waypoints = []
        
        # Descend to QR scanning height
        waypoints.append((0.0, 0.0, self.qr_scan_height, 0.0, 1.0))
        
        # Scan floor in grid pattern for QR codes
        qr_scan_positions = [
            (1.5, 1.5),   (0.0, 1.5),   (-1.5, 1.5),
            (1.5, 0.0),   (0.0, 0.0),   (-1.5, 0.0),
            (1.5, -1.5),  (0.0, -1.5),  (-1.5, -1.5),
        ]
        
        for x, y in qr_scan_positions:
            waypoints.append((x, y, self.qr_scan_height, 0.0, 1.5))  # Face down for QR scanning
        
        # Return to operational height
        waypoints.append((0.0, 0.0, self.room_scan_height, 0.0, 1.0))
        
        self.logger.info(f"Generated floor QR scan mission: {len(waypoints)} waypoints")
        return waypoints
    
    def generate_doorway_approach_mission(self, target_doorway_number: int) -> List[Tuple[float, float, float, float, float]]:
        """Generate mission to approach and pass through specific doorway"""
        waypoints = []
        
        target_doorway = self.find_doorway_by_number(target_doorway_number)
        if not target_doorway:
            self.logger.warning(f"Target doorway #{target_doorway_number} not found!")
            return waypoints
        
        # Move to approach position
        waypoints.append((target_doorway.approach_x, target_doorway.approach_y, 
                         self.doorway_pass_height, 0.0, 1.0))
        
        # Pass through doorway center
        waypoints.append((target_doorway.center_x, target_doorway.center_y, 
                         self.doorway_pass_height, 0.0, 1.0))
        
        # Move forward through doorway (1m past center)
        forward_x = target_doorway.center_x + (target_doorway.center_x - target_doorway.approach_x) * 0.8
        forward_y = target_doorway.center_y + (target_doorway.center_y - target_doorway.approach_y) * 0.8
        waypoints.append((forward_x, forward_y, self.doorway_pass_height, 0.0, 1.0))
        
        self.logger.info(f"Generated doorway approach mission for doorway #{target_doorway_number}: {len(waypoints)} waypoints")
        return waypoints
    
    def generate_return_home_mission(self) -> List[Tuple[float, float, float, float, float]]:
        """Generate mission to return to landing platform"""
        waypoints = []
        
        # Move to home position at safe height
        waypoints.append((self.home_position[0], self.home_position[1], 
                         self.room_scan_height, 0.0, 2.0))
        
        # Descend for landing
        waypoints.append((self.home_position[0], self.home_position[1], 
                         0.5, 0.0, 2.0))
        
        # Final landing
        waypoints.append((self.home_position[0], self.home_position[1], 
                         0.0, 0.0, 0.0))
        
        self.logger.info(f"Generated return home mission: {len(waypoints)} waypoints")
        return waypoints
    
    def generate_complete_competition_mission(self) -> List[Tuple[float, float, float, float, float]]:
        """
        Generate complete competition mission:
        1. Room scanning to detect doorways
        2. Floor QR scanning to get target
        Note: Doorway approach and return home missions generated dynamically
        """
        mission_waypoints = []
        
        # Phase 1: Fast room scan to detect all doorways
        room_scan = self.generate_room_scan_mission()
        mission_waypoints.extend(room_scan)
        
        # Phase 2: Floor QR code scanning
        floor_scan = self.generate_floor_qr_scan_mission()
        mission_waypoints.extend(floor_scan)
        
        # Note: Phase 3 (doorway approach) and Phase 4 (return home) 
        # will be added dynamically by mission controller after QR detection
        
        self.mission_sequence = mission_waypoints
        self.is_mission_active = True
        
        self.logger.info(f"Complete competition mission generated: {len(mission_waypoints)} waypoints")
        return mission_waypoints
    
    def get_next_mission_phase(self) -> Optional[List[Tuple[float, float, float, float, float]]]:
        """
        Get next phase of mission based on current state
        Returns waypoints for next phase or None if mission complete
        """
        if self.floor_qr_target and not self.find_doorway_by_number(self.floor_qr_target):
            self.logger.warning(f"Target doorway #{self.floor_qr_target} not detected yet!")
            return None
        
        if self.floor_qr_target and self.floor_qr_target not in self.doorway_sequence:
            # Generate doorway approach mission
            return self.generate_doorway_approach_mission(self.floor_qr_target)
        
        if self.doorway_sequence:  # Mission complete, return home
            return self.generate_return_home_mission()
        
        return None

    # ===============================
    # MISSION STATE MANAGEMENT
    # ===============================
    
    def start_mission(self):
        """Start the competition mission"""
        self.is_mission_active = True
        self.detected_doorways.clear()
        self.room_map_points.clear()
        self.doorway_sequence.clear()
        self.floor_qr_target = None
        self.logger.info("Competition mission started")
    
    def stop_mission(self):
        """Stop the competition mission"""
        self.is_mission_active = False
        self.logger.info("Competition mission stopped")
    
    def is_mission_complete(self) -> bool:
        """Check if competition mission is complete"""
        return (self.floor_qr_target is not None and 
                self.floor_qr_target in self.doorway_sequence)
    
    def get_mission_progress(self) -> dict:
        """Get current mission progress information"""
        return {
            'active': self.is_mission_active,
            'doorways_detected': len(self.detected_doorways),
            'map_points': len(self.room_map_points),
            'floor_target': self.floor_qr_target,
            'doorway_sequence': self.doorway_sequence.copy(),
            'mission_complete': self.is_mission_complete()
        }

    # ===============================
    # VISUALIZATION
    # ===============================
    
    def visualize_competition_map(self):
        """Visualize room map with doorways for competition"""
        if not hasattr(self, 'fig_comp'):
            plt.ion()
            self.fig_comp, self.ax_comp = plt.subplots(figsize=(12, 10))
        
        self.ax_comp.clear()
        
        # Plot room map
        if self.room_map_points:
            map_x, map_y = zip(*self.room_map_points)
            self.ax_comp.scatter(map_x, map_y, c='lightblue', s=0.5, alpha=0.6, label='Room walls')
        
        # Plot detected doorways
        for i, doorway in enumerate(self.detected_doorways):
            color = 'red' if not doorway.is_visited else 'green'
            marker = 'X' if doorway.qr_number == self.floor_qr_target else 'o'
            size = 150 if doorway.qr_number == self.floor_qr_target else 100
            
            # Doorway center
            self.ax_comp.scatter(doorway.center_x, doorway.center_y, c=color, s=size, 
                            marker=marker, edgecolors='black', linewidth=2,
                            label=f'Doorway {i+1}' if i == 0 else '')
            
            # Approach point
            self.ax_comp.scatter(doorway.approach_x, doorway.approach_y, c='orange', s=30, 
                            marker='o', alpha=0.8)
            
            # Connection line
            self.ax_comp.plot([doorway.center_x, doorway.approach_x], 
                            [doorway.center_y, doorway.approach_y], 
                            'orange', linestyle='--', alpha=0.7)
            
            # Doorway info
            info_text = f'D{i+1}'
            if doorway.qr_number:
                info_text += f'\nQR:{doorway.qr_number}'
            info_text += f'\n{doorway.width:.1f}m'
            
            self.ax_comp.text(doorway.center_x + 0.3, doorway.center_y + 0.3, info_text,
                            fontsize=8, bbox=dict(boxstyle="round,pad=0.3", 
                            facecolor="yellow" if doorway.qr_number == self.floor_qr_target else "lightgray", 
                            alpha=0.8))
        
        # Plot drone position
        try:
            drone_pos = self.position_sensor.get_position()
            self.ax_comp.scatter(drone_pos.x, drone_pos.y, c='blue', s=200, 
                            marker='^', label='Drone', edgecolors='black', linewidth=2)
        except:
            pass
        
        # Plot home position
        self.ax_comp.scatter(self.home_position[0], self.home_position[1], c='purple', s=150, 
                        marker='H', label='Home', edgecolors='black', linewidth=2)
        
        self.ax_comp.set_xlim(-8, 8)
        self.ax_comp.set_ylim(-8, 8)
        self.ax_comp.set_aspect('equal')
        self.ax_comp.grid(True, alpha=0.3)
        self.ax_comp.set_xlabel('X (meters)')
        self.ax_comp.set_ylabel('Y (meters)')
        
        title = f'Competition Map - {len(self.detected_doorways)} doorways'
        if self.floor_qr_target:
            title += f' | Target: #{self.floor_qr_target}'
        if self.doorway_sequence:
            title += f' | Sequence: {self.doorway_sequence}'
        
        self.ax_comp.set_title(title)
        self.ax_comp.legend()
        
        plt.pause(0.01)
    
    def print_full_status(self):
        """Print comprehensive competition status"""
        self.logger.info('=' * 70)
        self.logger.info('MAPCONTROLLER COMPETITION STATUS')
        self.logger.info('=' * 70)
        
        # Mission status
        progress = self.get_mission_progress()
        self.logger.info(f"Mission Active: {progress['active']}")
        self.logger.info(f"Mission Complete: {progress['mission_complete']}")
        
        # Mapping status
        self.logger.info(f"Room Map Points: {progress['map_points']}")
        self.logger.info(f"Detected Doorways: {progress['doorways_detected']}")
        
        # Doorway details
        for i, doorway in enumerate(self.detected_doorways):
            status = "VISITED" if doorway.is_visited else "UNVISITED"
            target_marker = " ← TARGET" if doorway.qr_number == self.floor_qr_target else ""
            self.logger.info(f"  Doorway {i+1}: {doorway} [{status}]{target_marker}")
        
        # Competition progress
        self.logger.info(f"Floor QR Target: {progress['floor_target']}")
        self.logger.info(f"Doorway Sequence: {progress['doorway_sequence']}")
        
        # Current position
        try:
            drone_pos = self.position_sensor.get_position()
            drone_yaw = self.imu_sensor.get_yaw()
            self.logger.info(f"Drone Position: ({drone_pos.x:.2f}, {drone_pos.y:.2f}, {drone_pos.z:.2f})")
            self.logger.info(f"Drone Yaw: {drone_yaw:.1f}°")
        except:
            self.logger.info("Drone Position: UNAVAILABLE")
        
        self.logger.info('=' * 70)
    
    def __str__(self) -> str:
        """String representation of MapController status"""
        return f'MapController - Doorways: {len(self.detected_doorways)} | ' \
               f'Target: {self.floor_qr_target} | ' \
               f'Sequence: {self.doorway_sequence} | ' \
               f'Map: {len(self.room_map_points)} points | ' \
               f'Active: {self.is_mission_active}'
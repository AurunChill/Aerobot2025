import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
import cv2
import numpy as np
import threading
import time

# ROS2 messages
from sensor_msgs.msg import Image
from geometry_msgs.msg import PoseStamped, Twist
from mavros_msgs.msg import State, ExtendedState
from mavros_msgs.srv import CommandBool, CommandTOL, SetMode

# Наши классы
from aerobot_qr_search.drone import Drone, MissionState, SearchPattern

from aerobot_qr_search.sensors_mavros import sensor_qos, \
    MavrosSensor, IMU_Sensor, Magnetometer, Barometer, GPS_Sensor, \
    Lidar, Camera, CameraDown, DepthCamera, DepthCloud

class AerobotQrSearch(Node):
    def __init__(self, drone_name: str = 'uav1'):
        super().__init__('aerobot_qr_search')
        self.drone_name = drone_name
        self.create_sensors()

    def create_sensors(self):
        self.imu_sensor = IMU_Sensor()
        self.magnetometer = Magnetometer()
        self.barometer = Barometer()
        self.gps_sensor = GPS_Sensor()
        self.lidar = Lidar()
        self.camera = Camera()
        self.camera_down = CameraDown()
        self.depth_camera = DepthCamera()
        self.depth_cloud = DepthCloud()

        sensors: list[MavrosSensor] = [
            self.imu_sensor, self.magnetometer, self.barometer,
            self.gps_sensor, self.lidar, self.camera, self.camera_down,
            self.depth_camera, self.depth_cloud
        ]

        for sensor in sensors:
            self.create_subscription(
                msg_type=sensor.msg_type,
                topic = self.drone_name + sensor.TOPIC,
                callback=sensor.subscribe_callback,
                qos_profile=sensor_qos
            )




# class AerobotNavigator(Node):
#     """Главная нода для управления дроном и обработки QR кодов
    
#     ВАЖНО: Методы работы с памятью дверей:
#     - find_door_in_memory() - использовать только внутри блока with self.qr_lock
#     - find_door_in_memory_safe() - использовать когда замок не захвачен
#     - mark_door_as_visited() - использовать только внутри блока with self.qr_lock
#     - mark_door_as_visited_safe() - использовать когда замок не захвачен
#     """
    
#     def __init__(self):
#         super().__init__('aerobot_navigator')
        
#         # Параметры миссии
#         self.max_search_time = 3000  # 5 минут при частоте 0.1с
#         self.total_search_time = 0
        
#         # QR данные и память дверей
#         self.floor_qr_code = None  # Текущий QR код с пола
#         self.door_memory = {}  # {door_code: {'position': pose, 'timestamp': time, 'visited': bool}}
#         self.sequence_codes = []  # Последовательность пройденных дверей
#         self.victory_sequence = []  # Последовательность для победы
#         self.current_target_door = None
#         self.qr_lock = threading.Lock()
        
#         # QoS профили
#         mavros_qos = QoSProfile(
#             reliability=ReliabilityPolicy.BEST_EFFORT,
#             history=HistoryPolicy.KEEP_LAST,
#             depth=10,
#             durability=DurabilityPolicy.VOLATILE
#         )
        
#         camera_qos = QoSProfile(
#             reliability=ReliabilityPolicy.BEST_EFFORT,  # Изменено на BEST_EFFORT (как UDP)
#             history=HistoryPolicy.KEEP_LAST,
#             depth=5,
#             durability=DurabilityPolicy.VOLATILE
#         )
        
#         # Создаем объект дрона
#         self.drone = Drone(self, namespace="/uav1")
        
#         # Создаем камеры с колбэками
#         self.bottom_camera = QRMavrosCam(
#             "Bottom Camera", 
#             position="bottom",
#             callback=self.on_qr_detection
#         )
        
#         self.front_camera = QRMavrosCam(
#             "Front Camera",
#             position="front", 
#             callback=self.on_qr_detection
#         )
        
#         self.depth_camera = DepthMavrosCam(
#             "Depth Camera",
#             room_callback=self.on_room_center_found
#         )
        
#         # MAVROS подписчики
#         self.state_sub = self.create_subscription(
#             State, '/uav1/mavros/state', self.drone.update_state, mavros_qos)
        
#         self.extended_state_sub = self.create_subscription(
#             ExtendedState, '/uav1/mavros/extended_state', 
#             self.drone.update_extended_state, mavros_qos)
        
#         self.pose_sub = self.create_subscription(
#             PoseStamped, '/uav1/mavros/local_position/pose', 
#             self.drone.update_pose, mavros_qos)
        
#         # Камеры подписчики
#         self.bottom_cam_sub = self.create_subscription(
#             Image, '/uav1/camera_down', 
#             self.bottom_camera.process_image, camera_qos)
        
#         self.front_cam_sub = self.create_subscription(
#             Image, '/uav1/camera', 
#             self.front_camera.process_image, camera_qos)
        
#         self.depth_cam_sub = self.create_subscription(
#             Image, '/uav1/depth_camera', 
#             self.depth_camera.process_image, camera_qos)
        
#         # MAVROS публикаторы
#         local_pos_pub = self.create_publisher(
#             PoseStamped, '/uav1/mavros/setpoint_position/local', mavros_qos)
        
#         velocity_pub = self.create_publisher(
#             Twist, '/uav1/mavros/setpoint_velocity/cmd_vel_unstamped', mavros_qos)
        
#         # Инициализируем публикаторы в дроне
#         self.drone.init_publishers(local_pos_pub, velocity_pub)
        
#         # MAVROS сервисы
#         self.get_logger().info("Waiting for MAVROS services...")
#         arming_client = self.create_client(CommandBool, '/uav1/mavros/cmd/arming')
#         takeoff_client = self.create_client(CommandTOL, '/uav1/mavros/cmd/takeoff')
#         landing_client = self.create_client(CommandTOL, '/uav1/mavros/cmd/land')
#         set_mode_client = self.create_client(SetMode, '/uav1/mavros/set_mode')
        
#         # Ждем сервисы
#         arming_client.wait_for_service()
#         takeoff_client.wait_for_service()
#         landing_client.wait_for_service()
#         set_mode_client.wait_for_service()
        
#         # Инициализируем сервисы в дроне
#         self.drone.init_services(arming_client, takeoff_client, landing_client, set_mode_client)
        
#         self.get_logger().info("MAVROS services ready!")
        
#         # Таймеры
#         self.mission_timer = self.create_timer(0.1, self.mission_timer_callback)
#         self.visualization_timer = self.create_timer(0.05, self.visualization_callback)
        
#         # Окна визуализации
#         cv2.namedWindow("Bottom Camera (Floor QR)", cv2.WINDOW_NORMAL)
#         cv2.namedWindow("Front Camera (Door QR)", cv2.WINDOW_NORMAL)
#         cv2.namedWindow("Depth Camera", cv2.WINDOW_NORMAL)
#         cv2.resizeWindow("Bottom Camera (Floor QR)", 640, 480)
#         cv2.resizeWindow("Front Camera (Door QR)", 640, 480)
#         cv2.resizeWindow("Depth Camera", 640, 480)
        
#         self.print_startup_info()
        
#     def print_startup_info(self):
#         """Вывод информации при запуске"""
#         self.get_logger().info("=" * 60)
#         self.get_logger().info("🚁 Aerobot QR Navigator - Ready!")
#         self.get_logger().info("=" * 60)
#         self.get_logger().info("📹 Camera Setup:")
#         self.get_logger().info("  - Bottom: /uav1/camera_down (Floor QR codes)")
#         self.get_logger().info("  - Front: /uav1/camera (Door QR codes)")
#         self.get_logger().info("  - Depth: /uav1/depth_camera (Room analysis)")
#         self.get_logger().info(f"🎯 Flight altitude: {self.drone.target_altitude}m")
#         self.get_logger().info("💾 Features:")
#         self.get_logger().info("  - Door memory system")
#         self.get_logger().info("  - Spiral search pattern")
#         self.get_logger().info("  - Room boundary detection")
#         self.get_logger().info("🎮 Press 'q' in any window to quit")
#         self.get_logger().info("=" * 60)
        
#     def on_qr_detection(self, detection, camera_position):
#         """Колбэк при обнаружении QR кода"""
#         qr_data = detection['data']
        
#         with self.qr_lock:
#             if camera_position == "bottom":
#                 self._process_floor_qr(qr_data)
#             elif camera_position == "front":
#                 self._process_door_qr(qr_data)
                
#             # НЕМЕДЛЕННАЯ проверка соответствия после обработки
#             if (self.floor_qr_code is not None and 
#                 isinstance(self.floor_qr_code, int) and
#                 self.floor_qr_code in self.door_memory and
#                 not self.door_memory[self.floor_qr_code]['visited'] and
#                 self.drone.mission_state == MissionState.SEARCHING):
                
#                 # ПРЕРЫВАЕМ ПОИСК НЕМЕДЛЕННО!
#                 self.get_logger().info(f"🚨 INTERRUPT! Found matching QR codes: floor={self.floor_qr_code}")
#                 self.current_target_door = self.door_memory[self.floor_qr_code]
#                 self.drone.mission_state = MissionState.NAVIGATING
#                 self.drone.emergency_stop()  # Останавливаем любое движение
#                 return
                
#     def _process_floor_qr(self, qr_data):
#         """Обработка QR кода с пола"""
#         if qr_data.isdigit():
#             floor_code = int(qr_data)
            
#             if self.floor_qr_code != floor_code:
#                 self.floor_qr_code = floor_code
                
#                 # Добавляем в победную последовательность
#                 if floor_code not in self.victory_sequence:
#                     self.victory_sequence.append(floor_code)
#                     self.get_logger().info(f"🏆 Victory sequence updated: {self.victory_sequence}")
                
#                 self.get_logger().info(f"🔍 Found NEW floor QR: {floor_code}")
                
#                 # Проверяем, есть ли такая дверь в памяти
#                 if floor_code in self.door_memory:
#                     self.get_logger().info(f"💡 Door {floor_code} already in memory! Ready to navigate.")
#                 else:
#                     self.get_logger().info(f"🔎 Door {floor_code} not in memory yet, continue searching...")
                
#         elif self._is_sequence_code(qr_data):
#             # Проверяем финальную платформу
#             if self.floor_qr_code != qr_data:
#                 expected_sequence = ''.join(map(str, self.victory_sequence))
#                 if qr_data == expected_sequence:
#                     self.floor_qr_code = qr_data
#                     self.get_logger().info(f"🎯 Found final landing platform: {qr_data}")
                    
#     def _process_door_qr(self, qr_data):
#         """Обработка QR кода двери"""
#         if qr_data.isdigit():
#             door_code = int(qr_data)
            
#             # Сохраняем в память дверей
#             if door_code not in self.door_memory:
#                 current_pose = self.drone.current_pose
#                 self.door_memory[door_code] = {
#                     'position': current_pose.pose.position,
#                     'pose': current_pose,
#                     'timestamp': time.time(),
#                     'visited': False
#                 }
#                 self.get_logger().info(
#                     f"💾 NEW door {door_code} saved at "
#                     f"({current_pose.pose.position.x:.1f}, {current_pose.pose.position.y:.1f})"
#                 )
                
#                 # Проверяем, совпадает ли с QR на полу
#                 if self.floor_qr_code == door_code:
#                     self.get_logger().info(f"🎯 MATCH! Door {door_code} matches floor QR!")
                
#     def on_room_center_found(self, center, boundaries):
#         """Колбэк при нахождении центра комнаты"""
#         self.drone.set_room_center(center)
#         self.get_logger().info(
#             f"📏 Room boundaries: F:{boundaries['front']:.1f}m, "
#             f"B:{boundaries['back']:.1f}m, L:{boundaries['left']:.1f}m, "
#             f"R:{boundaries['right']:.1f}m"
#         )
        
#     def _is_sequence_code(self, code):
#         """Проверка, является ли код финальной последовательностью"""
#         return len(code) > 1 and code.isdigit()
    
#     def find_door_in_memory(self, door_code):
#         """Поиск двери в памяти (предполагается, что замок уже захвачен)"""
#         # НЕ захватываем замок здесь - он должен быть захвачен вызывающим кодом
#         if door_code in self.door_memory:
#             door_info = self.door_memory[door_code]
#             self.get_logger().info(
#                 f"🧠 Found door {door_code} in memory at "
#                 f"({door_info['position'].x:.1f}, {door_info['position'].y:.1f})"
#             )
#             return door_info
#         else:
#             self.get_logger().warning(f"❓ Door {door_code} not found in memory")
#             return None
                
#     def mark_door_as_visited(self, door_code):
#         """Отметить дверь как посещенную (предполагается, что замок уже захвачен)"""
#         # НЕ захватываем замок здесь - он должен быть захвачен вызывающим кодом
#         if door_code in self.door_memory:
#             self.door_memory[door_code]['visited'] = True
            
#             if door_code not in self.sequence_codes:
#                 self.sequence_codes.append(door_code)
#                 self.get_logger().info(f"✅ Door {door_code} marked as visited")
#                 self.get_logger().info(f"📋 Sequence: {self.sequence_codes}")
                    
#     def find_door_in_memory_safe(self, door_code):
#         """Безопасный поиск двери в памяти (с захватом замка)"""
#         with self.qr_lock:
#             return self.find_door_in_memory(door_code)
            
#     def mark_door_as_visited_safe(self, door_code):
#         """Безопасная отметка двери как посещенной (с захватом замка)"""
#         with self.qr_lock:
#             self.mark_door_as_visited(door_code)
                    
#     def execute_search_pattern(self):
#         """Выполнение паттерна поиска"""
#         # ПОСТОЯННАЯ проверка - не нашли ли мы уже что нужно
#         with self.qr_lock:
#             if (self.floor_qr_code is not None and 
#                 isinstance(self.floor_qr_code, int) and
#                 self.floor_qr_code in self.door_memory and
#                 not self.door_memory[self.floor_qr_code]['visited']):
                
#                 self.get_logger().info("⚠️ Search pattern interrupted - matching QR codes already found!")
#                 self.drone.emergency_stop()
#                 # Устанавливаем target и переходим к навигации
#                 self.current_target_door = self.door_memory[self.floor_qr_code]
#                 self.drone.mission_state = MissionState.NAVIGATING
#                 return
        
#         if self.drone.search_pattern == SearchPattern.FINDING_CENTER:
#             # Ждем определения центра комнаты
#             if self.drone.room_center is not None:
#                 self.drone.search_pattern = SearchPattern.MOVING_TO_CENTER
#                 self.get_logger().info("🎯 Moving to room center...")
#             else:
#                 # Вращаемся пока анализируем
#                 self.drone.rotate_search()
#                 # Пытаемся вычислить центр
#                 center = self.depth_camera.calculate_room_center(self.drone.current_pose.pose.position)
#                 if center:
#                     self.drone.set_room_center(center)
                    
#         elif self.drone.search_pattern == SearchPattern.MOVING_TO_CENTER:
#             # Летим к центру
#             distance_xy, _ = self.drone.navigate_to_position(
#                 self.drone.room_center['x'], 
#                 self.drone.room_center['y']
#             )
            
#             if distance_xy < 0.5:
#                 self.drone.search_pattern = SearchPattern.SPIRAL_SEARCH
#                 self.get_logger().info("🌀 Starting spiral search...")
                
#         elif self.drone.search_pattern == SearchPattern.SPIRAL_SEARCH:
#             # Спиральный поиск
#             self.drone.spiral_search_step()
            
#         # Увеличиваем счетчик поиска
#         self.drone.search_timer += 1
#         if self.drone.search_timer % 100 == 0:  # Каждые 10 секунд
#             self.get_logger().info(
#                 f"🔍 Search: {self.drone.search_pattern.value}, "
#                 f"Floor QR: {self.floor_qr_code}, "
#                 f"Doors: {len(self.door_memory)}"
#             )
            
#     def navigate_to_door(self, door_info):
#         """Навигация к двери с более агрессивным подлетом"""
#         door_position = door_info['position']
#         current_pos = self.drone.current_pose.pose.position
        
#         dx = door_position.x - current_pos.x
#         dy = door_position.y - current_pos.y
#         distance_xy = np.sqrt(dx**2 + dy**2)
        
#         # Более агрессивные параметры для быстрого подлета
#         if distance_xy > 1.5:
#             # Далеко от двери - летим быстро
#             kp = 1.2
#             max_speed = self.drone.navigation_speed
#         else:
#             # Близко к двери - замедляемся для точного подлета
#             kp = 0.8
#             max_speed = self.drone.navigation_speed * 0.7
        
#         vx = np.clip(kp * dx, -max_speed, max_speed)
#         vy = np.clip(kp * dy, -max_speed, max_speed)
        
#         self.drone.send_velocity_command(vx, vy, 0.0, 0.0)
        
#         # Считаем дверь достигнутой при расстоянии 0.8м
#         return distance_xy < 0.8
    
#     def fly_through_door(self):
#         """Пролет через дверной проем"""
#         self.get_logger().info("🚪 Flying through the door!")
        
#         # Летим вперед с повышенной скоростью
#         fly_speed = 1.0  # м/с
#         fly_duration = 3.0  # секунды
        
#         start_time = time.time()
#         while time.time() - start_time < fly_duration:
#             self.drone.send_velocity_command(fly_speed, 0.0, 0.0, 0.0)
#             time.sleep(0.1)
        
#         # Останавливаемся после пролета
#         self.drone.emergency_stop()
#         self.get_logger().info("✅ Entered new room!")
    
#     def mission_timer_callback(self):
#         """Основной цикл миссии"""
#         # Проверяем асинхронные запросы
#         self.drone.check_pending_requests()
        
#         # ПРИОРИТЕТНАЯ ПРОВЕРКА - если нашли соответствие в ЛЮБОМ состоянии
#         if self.drone.mission_state in [MissionState.SEARCHING, MissionState.TAKEOFF]:
#             with self.qr_lock:
#                 if (self.floor_qr_code is not None and 
#                     isinstance(self.floor_qr_code, int) and
#                     self.floor_qr_code in self.door_memory and
#                     not self.door_memory[self.floor_qr_code]['visited']):
                    
#                     self.get_logger().info(f"🚨 PRIORITY INTERRUPT! Matching QR found: {self.floor_qr_code}")
#                     self.current_target_door = self.door_memory[self.floor_qr_code]
#                     self.drone.mission_state = MissionState.NAVIGATING
#                     self.drone.emergency_stop()
#                     return
        
#         if self.drone.mission_state == MissionState.IDLE:
#             if self.drone.is_connected:
#                 self.get_logger().info("🚀 Starting mission...")
#                 self.drone.mission_state = MissionState.SENDING_SETPOINTS
#                 self.drone.setpoint_counter = 0
                
#         elif self.drone.mission_state == MissionState.SENDING_SETPOINTS:
#             # Отправляем setpoints перед OFFBOARD
#             self.drone.send_position_target(
#                 self.drone.current_pose.pose.position.x,
#                 self.drone.current_pose.pose.position.y,
#                 self.drone.target_altitude
#             )
#             self.drone.setpoint_counter += 1
            
#             if self.drone.current_mode == "OFFBOARD":
#                 self.get_logger().info("✅ Already in OFFBOARD mode")
#                 if self.drone.is_armed:
#                     self.drone.mission_state = MissionState.TAKEOFF
#                 else:
#                     self.drone.mission_state = MissionState.ARMING
#             elif self.drone.setpoint_counter > 20:
#                 self.drone.set_mode_async("OFFBOARD")
#                 self.drone.mission_state = MissionState.ARMING
                
#         elif self.drone.mission_state == MissionState.ARMING:
#             # Армирование
#             self.drone.hover()
            
#             if self.drone.is_armed:
#                 self.get_logger().info("✅ Armed, starting takeoff...")
#                 self.drone.mission_state = MissionState.TAKEOFF
#             elif self.drone.pending_arm is None:
#                 self.drone.arm_async()
                
#         elif self.drone.mission_state == MissionState.TAKEOFF:
#             # Взлет
#             self.drone.send_position_target(
#                 self.drone.current_pose.pose.position.x,
#                 self.drone.current_pose.pose.position.y,
#                 self.drone.target_altitude
#             )
            
#             if self.drone.is_armed and abs(self.drone.current_altitude - self.drone.target_altitude) < 0.3:
#                 self.get_logger().info("🔍 Takeoff complete! Starting search...")
#                 self.drone.reset_search_pattern()
#                 self.drone.mission_state = MissionState.SEARCHING
                
#         elif self.drone.mission_state == MissionState.SEARCHING:
#             # СНАЧАЛА проверяем, не нашли ли мы уже то, что нужно
#             with self.qr_lock:
#                 # Проверяем соответствие QR кодов
#                 if (self.floor_qr_code is not None and 
#                     isinstance(self.floor_qr_code, int)):
                    
#                     door_info = self.find_door_in_memory(self.floor_qr_code)
                    
#                     if door_info is not None and not door_info['visited']:
#                         self.get_logger().info(
#                             f"🚪 IMMEDIATELY flying to door {self.floor_qr_code} "
#                             f"at ({door_info['position'].x:.1f}, {door_info['position'].y:.1f})"
#                         )
#                         self.current_target_door = door_info
#                         self.drone.mission_state = MissionState.NAVIGATING
#                         # Останавливаем любое текущее движение
#                         self.drone.emergency_stop()
#                         return  # Выходим сразу, не выполняя поиск
                        
#                 # Проверяем финальную платформу
#                 elif (self.floor_qr_code is not None and 
#                       isinstance(self.floor_qr_code, str) and 
#                       self._is_sequence_code(self.floor_qr_code) and
#                       len(self.victory_sequence) > 0):
                    
#                     expected_sequence = ''.join(map(str, self.victory_sequence))
#                     if self.floor_qr_code == expected_sequence:
#                         self.get_logger().info(f"🏁 Found final platform! Landing...")
#                         self.drone.mission_state = MissionState.LANDING
#                         # Останавливаем любое текущее движение
#                         self.drone.emergency_stop()
#                         return  # Выходим сразу
            
#             # ТОЛЬКО если ничего не нашли - выполняем поиск
#             self.execute_search_pattern()
#             self.total_search_time += 1
            
#             # Проверка таймаута
#             if self.total_search_time > self.max_search_time:
#                 self.get_logger().error("⏰ Search timeout! Landing...")
#                 self.drone.mission_state = MissionState.LANDING
#                 return
                        
#         elif self.drone.mission_state == MissionState.NAVIGATING:
#             # Навигация к двери
#             door_reached = self.navigate_to_door(self.current_target_door)
            
#             if door_reached:
#                 # Отмечаем дверь как посещенную
#                 self.mark_door_as_visited_safe(self.floor_qr_code)
                
#                 # Пролетаем через дверь
#                 self.fly_through_door()
                
#                 # Сбрасываем данные для новой комнаты
#                 with self.qr_lock:
#                     self.floor_qr_code = None
#                     self.current_target_door = None
                    
#                 self.get_logger().info("🔄 Starting search in new room...")
#                 self.drone.reset_search_pattern()
#                 self.drone.mission_state = MissionState.SEARCHING
                
#         elif self.drone.mission_state == MissionState.LANDING:
#             if self.drone.pending_land is None:
#                 self.get_logger().info("🛬 Landing...")
#                 self.get_logger().info(f"🏆 Victory sequence: {''.join(map(str, self.victory_sequence))}")
#                 self.get_logger().info(f"📋 Doors passed: {' -> '.join(map(str, self.sequence_codes))}")
#                 self.drone.land_async()
#                 self.drone.mission_state = MissionState.COMPLETED
                
#         elif self.drone.mission_state == MissionState.COMPLETED:
#             pass  # Миссия завершена
            
#     def visualization_callback(self):
#         """Визуализация камер"""
#         # Bottom camera
#         bottom_img = self.bottom_camera.get_current_image()
#         if bottom_img is not None:
#             extra_info = [
#                 f"Floor QR: {self.floor_qr_code}",
#                 f"Victory seq: {'-'.join(map(str, self.victory_sequence)) if self.victory_sequence else 'None'}"
#             ]
#             vis_bottom = self.bottom_camera.draw_detections(
#                 bottom_img, 
#                 self.drone.mission_state.value,
#                 self.drone.current_altitude,
#                 extra_info
#             )
#             cv2.imshow("Bottom Camera (Floor QR)", vis_bottom)
            
#         # Front camera
#         front_img = self.front_camera.get_current_image()
#         if front_img is not None:
#             # Формируем список дверей
#             door_list = []
#             for door_code, door_info in self.door_memory.items():
#                 status = "✓" if door_info['visited'] else "○"
#                 door_list.append(f"{door_code}{status}")
            
#             extra_info = [
#                 f"Doors: {', '.join(door_list) if door_list else 'None'}",
#                 f"Sequence: {'-'.join(map(str, self.sequence_codes)) if self.sequence_codes else 'None'}"
#             ]
#             vis_front = self.front_camera.draw_detections(
#                 front_img,
#                 self.drone.mission_state.value,
#                 self.drone.current_altitude,
#                 extra_info
#             )
#             cv2.imshow("Front Camera (Door QR)", vis_front)
            
#         # Depth camera
#         depth_vis = self.depth_camera.visualize_depth()
#         if depth_vis is not None:
#             cv2.imshow("Depth Camera", depth_vis)
            
#         # Проверка нажатия клавиш
#         key = cv2.waitKey(1) & 0xFF
#         if key == ord('q'):
#             self.get_logger().info("🛑 Stopping by user request")
#             rclpy.shutdown()
            
#     def __del__(self):
#         """Деструктор"""
#         self.drone.cleanup()
#         cv2.destroyAllWindows()


def main(args=None):
    rclpy.init(args=args)
    
    navigator = AerobotQrSearch()
    
    try:
        rclpy.spin(navigator)
    except KeyboardInterrupt:
        navigator.get_logger().info("Mission interrupted")
    finally:
        navigator.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
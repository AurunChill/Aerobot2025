#!/usr/bin/env python3

import numpy as np
import threading
import time
from enum import Enum
from geometry_msgs.msg import PoseStamped, Twist
from std_msgs.msg import Header
from mavros_msgs.msg import State, ExtendedState
from mavros_msgs.srv import CommandBool, CommandTOL, SetMode


class MissionState(Enum):
    """Состояния миссии"""
    IDLE = "IDLE"
    SENDING_SETPOINTS = "SENDING_SETPOINTS"
    ARMING = "ARMING"
    TAKEOFF = "TAKEOFF"
    SEARCHING = "SEARCHING"
    NAVIGATING = "NAVIGATING"
    LANDING = "LANDING"
    COMPLETED = "COMPLETED"


class SearchPattern(Enum):
    """Паттерны поиска"""
    FINDING_CENTER = "finding_center"
    MOVING_TO_CENTER = "moving_to_center"
    SPIRAL_SEARCH = "spiral_search"
    ROTATE = "rotate"


class Drone:
    """Класс управления дроном через MAVROS"""
    
    def __init__(self, node, namespace="/uav1"):
        self.node = node
        self.namespace = namespace
        self.logger = node.get_logger()
        
        # Параметры полета
        self.target_altitude = 2.2
        self.search_speed = 0.8  # рад/с для поворота
        self.navigation_speed = 1.5  # м/с для полета
        
        # Состояние дрона
        self.current_state = State()
        self.extended_state = ExtendedState()
        self.current_pose = PoseStamped()
        self.state_lock = threading.Lock()
        
        # Состояние миссии
        self.mission_state = MissionState.IDLE
        self.setpoint_counter = 0
        
        # Параметры поиска
        self.search_pattern = SearchPattern.FINDING_CENTER
        self.search_timer = 0
        self.room_center = None
        self.spiral_radius = 0.5
        self.spiral_angle = 0.0
        self.spiral_increment = 0.1
        self.max_spiral_radius = 3.0
        
        # Асинхронные запросы
        self.pending_set_mode = None
        self.pending_arm = None
        self.pending_land = None
        
        # Публикаторы (инициализируются в init_publishers)
        self.local_pos_pub = None
        self.velocity_pub = None
        
        # Сервисы (инициализируются в init_services)
        self.arming_client = None
        self.takeoff_client = None
        self.landing_client = None
        self.set_mode_client = None
        
    def init_publishers(self, local_pos_pub, velocity_pub):
        """Инициализация публикаторов (вызывается из ноды)"""
        self.local_pos_pub = local_pos_pub
        self.velocity_pub = velocity_pub
        
    def init_services(self, arming_client, takeoff_client, landing_client, set_mode_client):
        """Инициализация сервисов (вызывается из ноды)"""
        self.arming_client = arming_client
        self.takeoff_client = takeoff_client
        self.landing_client = landing_client
        self.set_mode_client = set_mode_client
        
    def update_state(self, msg):
        """Обновление состояния дрона"""
        with self.state_lock:
            self.current_state = msg
            
    def update_extended_state(self, msg):
        """Обновление расширенного состояния"""
        with self.state_lock:
            self.extended_state = msg
            
    def update_pose(self, msg):
        """Обновление позиции дрона"""
        self.current_pose = msg
        
    @property
    def current_altitude(self):
        """Текущая высота"""
        return self.current_pose.pose.position.z
    
    @property
    def is_connected(self):
        """Проверка подключения"""
        with self.state_lock:
            return self.current_state.connected
    
    @property
    def is_armed(self):
        """Проверка армирования"""
        with self.state_lock:
            return self.current_state.armed
    
    @property
    def current_mode(self):
        """Текущий режим полета"""
        with self.state_lock:
            return self.current_state.mode
    
    def send_position_target(self, x, y, z):
        """Отправка целевой позиции"""
        pose = PoseStamped()
        pose.header = Header()
        pose.header.stamp = self.node.get_clock().now().to_msg()
        pose.header.frame_id = "map"
        
        pose.pose.position.x = x
        pose.pose.position.y = y
        pose.pose.position.z = z
        pose.pose.orientation.w = 1.0
        
        self.local_pos_pub.publish(pose)
        
    def send_velocity_command(self, vx, vy, vz, yaw_rate=0.0):
        """Отправка команды скорости"""
        cmd = Twist()
        cmd.linear.x = vx
        cmd.linear.y = vy
        cmd.linear.z = vz
        cmd.angular.z = yaw_rate
        
        self.velocity_pub.publish(cmd)
        
    def hover(self):
        """Зависание на месте"""
        self.send_position_target(
            self.current_pose.pose.position.x,
            self.current_pose.pose.position.y,
            self.current_pose.pose.position.z
        )
        
    def arm_async(self):
        """Асинхронное армирование"""
        if self.pending_arm is not None:
            return False
            
        req = CommandBool.Request()
        req.value = True
        
        try:
            self.pending_arm = self.arming_client.call_async(req)
            self.logger.info("🔧 Arming request sent...")
            return True
        except Exception as e:
            self.logger.error(f"Failed to send arm request: {e}")
            self.pending_arm = None
            return False
    
    def set_mode_async(self, mode):
        """Асинхронная установка режима"""
        if self.pending_set_mode is not None:
            return
            
        req = SetMode.Request()
        req.custom_mode = mode
        
        try:
            self.pending_set_mode = self.set_mode_client.call_async(req)
            self.logger.info(f"⚡ Set mode request sent: {mode}")
        except Exception as e:
            self.logger.error(f"Failed to send set mode request: {e}")
            self.pending_set_mode = None
    
    def land_async(self):
        """Асинхронная посадка"""
        if self.pending_land is not None:
            return
            
        req = CommandTOL.Request()
        req.altitude = 0.0
        
        try:
            self.pending_land = self.landing_client.call_async(req)
            self.logger.info("🛬 Landing request sent...")
        except Exception as e:
            self.logger.error(f"Failed to send land request: {e}")
            self.pending_land = None
    
    def check_pending_requests(self):
        """Проверка статуса асинхронных запросов"""
        # Проверяем set_mode
        if self.pending_set_mode is not None:
            if self.pending_set_mode.done():
                try:
                    response = self.pending_set_mode.result()
                    if response.mode_sent:
                        self.logger.info("✅ Mode set successfully")
                    else:
                        self.logger.error("❌ Failed to set mode")
                except Exception as e:
                    self.logger.error(f"Set mode error: {e}")
                finally:
                    self.pending_set_mode = None
        
        # Проверяем arm
        if self.pending_arm is not None:
            if self.pending_arm.done():
                try:
                    response = self.pending_arm.result()
                    if response.success:
                        self.logger.info("✅ Drone armed successfully")
                    else:
                        self.logger.error("❌ Failed to arm drone")
                except Exception as e:
                    self.logger.error(f"Arming error: {e}")
                finally:
                    self.pending_arm = None
        
        # Проверяем land
        if self.pending_land is not None:
            if self.pending_land.done():
                try:
                    response = self.pending_land.result()
                    if response.success:
                        self.logger.info("✅ Landing successful")
                    else:
                        self.logger.error("❌ Landing failed")
                except Exception as e:
                    self.logger.error(f"Landing error: {e}")
                finally:
                    self.pending_land = None
    
    def navigate_to_position(self, target_x, target_y, target_z=None):
        """Навигация к позиции с возвратом расстояния"""
        if target_z is None:
            target_z = self.target_altitude
            
        current_pos = self.current_pose.pose.position
        
        dx = target_x - current_pos.x
        dy = target_y - current_pos.y
        dz = target_z - current_pos.z
        
        distance_xy = np.sqrt(dx**2 + dy**2)
        distance_3d = np.sqrt(dx**2 + dy**2 + dz**2)
        
        # Пропорциональное управление
        kp = 0.8
        vx = np.clip(kp * dx, -self.navigation_speed, self.navigation_speed)
        vy = np.clip(kp * dy, -self.navigation_speed, self.navigation_speed)
        vz = np.clip(kp * dz, -0.5, 0.5)  # Ограничиваем вертикальную скорость
        
        self.send_velocity_command(vx, vy, vz)
        
        return distance_xy, distance_3d
    
    def rotate_search(self, speed=None):
        """Поиск с вращением"""
        if speed is None:
            speed = self.search_speed
        self.send_velocity_command(0.0, 0.0, 0.0, speed)
    
    def spiral_search_step(self):
        """Один шаг спирального поиска"""
        if self.room_center is None:
            return False
            
        self.spiral_angle += 0.2
        
        # Увеличиваем радиус после полного оборота
        if self.spiral_angle > 2 * np.pi:
            self.spiral_radius += self.spiral_increment
            self.spiral_angle = 0.0
            
        # Проверяем максимальный радиус
        if self.spiral_radius > self.max_spiral_radius:
            self.spiral_radius = 0.5
            self.logger.info("🔄 Restarting spiral search...")
            
        # Вычисляем целевую позицию
        target_x = self.room_center['x'] + self.spiral_radius * np.cos(self.spiral_angle)
        target_y = self.room_center['y'] + self.spiral_radius * np.sin(self.spiral_angle)
        
        # Навигация к точке
        distance_xy, _ = self.navigate_to_position(target_x, target_y)
        
        # Добавляем небольшое вращение
        current_pos = self.current_pose.pose.position
        dx = target_x - current_pos.x
        dy = target_y - current_pos.y
        
        kp = 1.0
        vx = np.clip(kp * dx, -self.navigation_speed, self.navigation_speed)
        vy = np.clip(kp * dy, -self.navigation_speed, self.navigation_speed)
        yaw_rate = self.search_speed * 0.3
        
        self.send_velocity_command(vx, vy, 0.0, yaw_rate)
        
        return True
    
    def set_room_center(self, center):
        """Установка центра комнаты для поиска"""
        self.room_center = center
        self.search_pattern = SearchPattern.MOVING_TO_CENTER
        self.logger.info(f"🎯 Room center set: ({center['x']:.1f}, {center['y']:.1f})")
    
    def reset_search_pattern(self):
        """Сброс паттерна поиска"""
        self.search_pattern = SearchPattern.FINDING_CENTER
        self.search_timer = 0
        self.room_center = None
        self.spiral_radius = 0.5
        self.spiral_angle = 0.0
        
    def get_status_info(self):
        """Получить информацию о статусе дрона"""
        return {
            'connected': self.is_connected,
            'armed': self.is_armed,
            'mode': self.current_mode,
            'altitude': self.current_altitude,
            'mission_state': self.mission_state.value,
            'search_pattern': self.search_pattern.value,
            'position': {
                'x': self.current_pose.pose.position.x,
                'y': self.current_pose.pose.position.y,
                'z': self.current_pose.pose.position.z
            }
        }
    
    def emergency_stop(self):
        """Экстренная остановка"""
        self.send_velocity_command(0.0, 0.0, 0.0, 0.0)
        self.hover()
        
    def cleanup(self):
        """Очистка ресурсов"""
        # Отменяем pending запросы
        if self.pending_set_mode is not None:
            self.pending_set_mode.cancel()
        if self.pending_arm is not None:
            self.pending_arm.cancel()
        if self.pending_land is not None:
            self.pending_land.cancel()
import rclpy
from rclpy.node import Node
from mavros_msgs.srv import SetMode, CommandBool
from mavros_msgs.msg import State
from geometry_msgs.msg import PoseStamped, Twist
from std_msgs.msg import Header
import time
import cv2
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, LaserScan
import pyzbar.pyzbar as pyzbar
import threading


class TestNode(Node):
    def __init__(self):
        super().__init__('test_node')

        # Инициализация сервисов, паблишеров и подписок
        self.set_mode_client = self.create_client(SetMode, '/uav1/mavros/set_mode')
        self.arming_client = self.create_client(CommandBool, '/uav1/mavros/cmd/arming')
        self.local_pos_pub = self.create_publisher(PoseStamped, '/uav1/mavros/setpoint_position/local', 10)
        self.velocity_pub = self.create_publisher(Twist, '/uav1/mavros/setpoint_velocity/cmd_vel_unstamped', 10)

        self.state_sub = self.create_subscription(State, '/uav1/mavros/state', self.state_cb, 10)
        self.camera_sub = self.create_subscription(Image, '/uav1/camera_down', self.camera_cb, 10)
        self.camera_sub_2 = self.create_subscription(Image, '/uav1/camera', self.camera_cb_2, 10)
        self.lidar_sub = self.create_subscription(LaserScan, '/uav1/scan', self.lidar_cb, 10)

        self.bridge = CvBridge()

        # Инициализация переменных состояния
        self.current_state = None
        self.qr_data_floor = None
        self.qr_data_door = None
        self.min_distance = 0.5
        self.qr_search_thread = None
        self.qr_search_active = False
        self.lidar_ranges = []

        self.state = 'IDLE'  # Возможные состояния: IDLE, SEARCHING_DOOR_QR, SEARCHING_FLOOR_QR, etc.
        self.state_lock = threading.Lock()

        self.test_services()

    def state_cb(self, msg):
        self.current_state = msg

    def camera_cb(self, msg):
        with self.state_lock:
            if self.state != 'SEARCHING_FLOOR_QR':
                return

        image = self.convert_image(msg)
        qr_code_data, qr_position = self.detect_qr_code(image)

        if qr_code_data:
            self.get_logger().info(f'QR-код на полу найден: {qr_code_data}')
            self.qr_data_floor = qr_code_data

            with self.state_lock:
                self.state = 'SEARCHING_DOOR_QR'

            self.stop_drone()
            self.start_search_for_qr_door()

    def camera_cb_2(self, msg):
        with self.state_lock:
            if self.state != 'SEARCHING_DOOR_QR':
                return

        cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

        if not self.qr_data_floor:
            return

        qr_code_data, qr_position = self.detect_qr_code(cv_image)

        if qr_code_data:
            if qr_code_data == self.qr_data_floor:
                self.get_logger().info(f'QR-код над дверью найден и совпадает: {qr_code_data}')
                self.qr_data_door = qr_code_data
                self.approach_qr_door(qr_position)
                self.stop_movement()

                with self.state_lock:
                    self.state = 'IDLE'
            else:
                self.get_logger().info(f'Найден QR-код над дверью "{qr_code_data}", который не совпадает с QR-кодом на полу "{self.qr_data_floor}".')
        else:
            self.get_logger().info('QR-код над дверью не найден.')

    def convert_image(self, msg):
        return cv2.cvtColor(self.bridge.imgmsg_to_cv2(msg, "bgr8"), cv2.COLOR_BGR2GRAY)

    def detect_qr_code(self, image):
        decoded_objects = pyzbar.decode(image)
        for obj in decoded_objects:
            return obj.data.decode('utf-8'), obj.rect
        return None, None

    def approach_qr_door(self, qr_position):
        self.get_logger().info('Подлетаем к QR-коду над дверью.')
        twist = Twist()
        if qr_position:
            twist.linear.x = 0.2
            twist.linear.z = 0.0
            twist.angular.z = 0.0
            self.velocity_pub.publish(twist)
            time.sleep(2)
            threading.Thread(target=self.fly_through_door).start()

    def fly_through_door(self):
        self.get_logger().info('Пролетаем через дверной проем.')
        twist = Twist()
        twist.linear.x = 0.5
        self.velocity_pub.publish(twist)
        time.sleep(3)

        if self.is_in_new_room():
            self.get_logger().info('Дрон в новой комнате, начинаем поиск QR-кода на полу.')
            self.stop_movement()
            self.qr_data_door = None
            self.qr_data_floor = None
            with self.state_lock:
                self.state = 'SEARCHING_FLOOR_QR'
            self.start_search_for_qr()
        else:
            self.get_logger().info('Дрон не в новой комнате.')

    def is_in_new_room(self):
        return min(self.lidar_ranges) > 2.0 if self.lidar_ranges else False

    def lidar_cb(self, msg):
        self.lidar_ranges = msg.ranges
        if min(msg.ranges) < self.min_distance:
            self.get_logger().info('Слишком близко к препятствию, изменение направления.')
            self.change_direction()

    def change_direction(self):
        twist = Twist()
        twist.angular.z = -0.5
        self.velocity_pub.publish(twist)
        time.sleep(1)

    def search_for_qr(self):
        self.get_logger().info('Начало поиска QR-кода на полу...')
        twist = Twist()
        linear_speed, angular_speed = 0.5, 0.5
        twist.linear.z = 0.0

        while True:
            with self.state_lock:
                if self.state != 'SEARCHING_FLOOR_QR' or self.qr_data_floor or not rclpy.ok():
                    break
            twist.linear.x = linear_speed
            twist.angular.y = angular_speed
            self.velocity_pub.publish(twist)
            time.sleep(0.1)

        if self.qr_data_floor:
            self.get_logger().info('QR-код на полу найден, остановка движения.')
            self.stop_movement()
            with self.state_lock:
                self.state = 'SEARCHING_DOOR_QR'
            self.start_search_for_qr_door()

    def search_for_qr_door(self):
        self.get_logger().info('Начало поиска QR-кода над дверью...')
        twist = Twist()
        twist.angular.z = 0.5

        while True:
            with self.state_lock:
                if self.state != 'SEARCHING_DOOR_QR' or self.qr_data_door or not rclpy.ok():
                    break
            twist.linear.x = 0.0
            self.velocity_pub.publish(twist)
            time.sleep(0.1)

        if self.qr_data_door:
            self.stop_movement()
            with self.state_lock:
                self.state = 'IDLE'
            self.get_logger().info('Поиск QR-кода завершен.')

    def start_search_for_qr(self):
        if self.qr_search_thread and self.qr_search_thread.is_alive():
            return
        self.qr_search_active = True
        self.qr_search_thread = threading.Thread(target=self.search_for_qr)
        self.qr_search_thread.start()

    def start_search_for_qr_door(self):
        with self.state_lock:
            if self.state != 'SEARCHING_DOOR_QR' or self.qr_search_active:
                return
        self.qr_search_thread = threading.Thread(target=self.search_for_qr_door)
        self.qr_search_thread.start()

    def stop_movement(self):
        self.velocity_pub.publish(Twist())

    def stop_drone(self):
        self.get_logger().info('Остановка дрона из-за обнаружения QR-кода.')
        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = 0.0
        pose.pose.position.y = 0.0
        pose.pose.position.z = 2.5
        self.local_pos_pub.publish(pose)

    def test_services(self):
        while not self.current_state or not self.current_state.connected:
            rclpy.spin_once(self)

        if self.arming_client.wait_for_service(timeout_sec=5.0):
            req = CommandBool.Request()
            req.value = True
            future = self.arming_client.call_async(req)
            rclpy.spin_until_future_complete(self, future)
            if future.result() and future.result().success:
                self.get_logger().info('Дрон вооружен')
            else:
                self.get_logger().error('Не удалось вооружить дрон')
        else:
            self.get_logger().error('Сервис армирования недоступен')

        if self.set_mode_client.wait_for_service(timeout_sec=5.0):
            req = SetMode.Request()
            req.custom_mode = 'OFFBOARD'
            future = self.set_mode_client.call_async(req)
            rclpy.spin_until_future_complete(self, future)
            if future.result() and future.result().mode_sent:
                self.get_logger().info('Режим OFFBOARD установлен')
            else:
                self.get_logger().error('Не удалось установить режим OFFBOARD')
        else:
            self.get_logger().error('Сервис установки режима недоступен')

        self.takeoff()

        with self.state_lock:
            self.state = 'SEARCHING_FLOOR_QR'
        self.start_search_for_qr()

    def takeoff(self):
        self.get_logger().info('Попытка взлета...')
        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.z = 2.4

        for _ in range(100):
            if self.qr_data_floor:
                break
            self.local_pos_pub.publish(pose)
            rclpy.spin_once(self)
            time.sleep(0.1)

        self.get_logger().info('Команда на взлет отправлена.')

        for _ in range(20):
            self.local_pos_pub.publish(pose)
            rclpy.spin_once(self)
            time.sleep(0.1)

    def land(self):
        self.get_logger().info('Посадка...')
        if self.set_mode_client.wait_for_service(timeout_sec=5.0):
            req = SetMode.Request()
            req.custom_mode = 'AUTO.LAND'
            future = self.set_mode_client.call_async(req)
            rclpy.spin_until_future_complete(self, future)
            if future.result() and future.result().mode_sent:
                self.get_logger().info('Режим посадки установлен')
            else:
                self.get_logger().error('Не удалось установить режим посадки')
        else:
            self.get_logger().error('Сервис установки режима недоступен')


def main(args=None):
    rclpy.init(args=args)
    node = TestNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()

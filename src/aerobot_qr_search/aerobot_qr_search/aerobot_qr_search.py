#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
import cv2

from aerobot_qr_search.drone import Drone
from aerobot_qr_search.missions.qr_miss import QrMiss
from aerobot_qr_search.missions.obj_miss import ObjMiss
from aerobot_qr_search.missions.debug_mission import DebugMission
from aerobot_qr_search.visualizer import Visualizer


class AerobotQrSearch(Node):
    def __init__(self, drone_name: str = 'uav1', debug: bool = True):
        super().__init__('aerobot_qr_search')
        self.visualizer = Visualizer()
        self.visualizer.start()
        
        # Предполагается, что класс Drone теперь принимает и использует новые асинхронные клиенты
        drone = Drone(
            drone_name=drone_name, 
            node=self,
            visualizer=self.visualizer
        )
        
        self.mission = DebugMission(drone=drone) if debug else ObjMiss(drone=drone)
        
        # Используем таймер ROS 2 для отложенного запуска миссии.
        # Это дает время всем сервисам и топикам полностью "проснуться".
        self.get_logger().info("Mission will start in 5 seconds...")
        self.create_timer(5.0, self.start_mission_callback)

    def start_mission_callback(self):
        """One-shot timer callback to start the mission."""
        # Этот колбэк сработает только один раз. Для надежности можно было бы
        # сохранить таймер и отменить его, но для одноразового это не обязательно.
        self.mission.start()


def main(args=None):
    rclpy.init(args=args)
    navigator = AerobotQrSearch(debug=False)
    try:
        # Используем стандартный однопоточный executor. MultiThreadedExecutor не нужен.
        rclpy.spin(navigator)
    except KeyboardInterrupt:
        navigator.get_logger().info("Mission interrupted by user (Ctrl+C)")
    finally:
        navigator.get_logger().info("Shutting down")
        navigator.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
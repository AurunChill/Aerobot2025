from threading import Timer

import rclpy
from rclpy.node import Node
import cv2

from aerobot_qr_search.drone import Drone
from aerobot_qr_search.mission_controller import MissionController
from aerobot_qr_search.missions.qr_mission import QRMission
from aerobot_qr_search.missions.debug_mission import DebugMission
from aerobot_qr_search.visualizer import Visualizer


class AerobotQrSearch(Node):
    def __init__(self, drone_name: str = 'uav1'):
        super().__init__('aerobot_qr_search')
        self.visualizer = Visualizer()
        self.visualizer.start()
        drone = Drone(
            drone_name=drone_name, 
            node=self,
            visualizer=self.visualizer
        )
        # mission = DebugMission(drone=drone)
        mission = QRMission(drone=drone)
        controller = MissionController(drone=drone)
        Timer(3.0, controller.start_mission, [mission]).start()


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
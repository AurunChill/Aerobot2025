from threading import Timer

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
        drone = Drone(
            drone_name=drone_name, 
            node=self,
            visualizer=self.visualizer
        )
        mission = DebugMission(drone=drone) if debug else ObjMiss(drone=drone) # QrMiss(drone=drone)
        Timer(5.0, mission.start).start()


def main(args=None):
    rclpy.init(args=args)
    navigator = AerobotQrSearch(debug=False)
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
from threading import Timer

import rclpy
from rclpy.node import Node
import cv2

from aerobot_qr_search.drone import Drone
from aerobot_qr_search.mission_controller import MissionController
from aerobot_qr_search.map_controller import MapController
from aerobot_qr_search.missions import DebugMission, LidarMission



class AerobotQrSearch(Node):
    def __init__(self, drone_name: str = 'uav1'):
        super().__init__('aerobot_qr_search')
        drone = Drone(
            drone_name=drone_name, 
            node=self
        )
        map_controller = MapController(
            lidar_sensor=drone.lidar,
            position_sensor=drone.loc_pos_sensor,
            imu_sensor=drone.imu_sensor,
            logger=self.get_logger()
        )
        mission = LidarMission(map_controller=map_controller)
        mission = DebugMission()
        controller = MissionController(drone=drone)
        Timer(5.0, controller.start_mission, [mission]).start()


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
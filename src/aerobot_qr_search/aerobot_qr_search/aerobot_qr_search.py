#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
import cv2

from aerobot_qr_search.drone import Drone
from aerobot_qr_search.missions.race_mission import RaceMission
from aerobot_qr_search.missions.debug_mission import DebugMission
from aerobot_qr_search.visualizer import Visualizer


class AerobotQrSearch(Node):
    def __init__(self, drone_name: str = 'uav1', debug: bool = True):
        super().__init__('aerobot_qr_search')
        self.visualizer = Visualizer()
        # self.visualizer.start()
        
        drone = Drone(
            drone_name=drone_name, 
            node=self,
            visualizer=self.visualizer
        )
        
        self.mission = DebugMission(drone=drone) if debug else RaceMission(drone=drone)
        
        self.get_logger().info("Mission will start in 5 seconds...")
        self.create_timer(3.5, self.start_mission_callback)

    def start_mission_callback(self):
        """One-shot timer callback to start the mission."""
        self.mission.start()


def main(args=None):
    rclpy.init(args=args)
    navigator = AerobotQrSearch(debug=False)
    try:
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
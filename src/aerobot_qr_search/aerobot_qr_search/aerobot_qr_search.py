#!/usr/bin/env python3

"""
Main entry point for Aerobot QR Search ROS2 application.

Initializes and runs the drone mission controller for QR code search operations.
"""

import cv2
from   threading import Timer

import rclpy
from   rclpy.node import Node

from   aerobot_qr_search.drone import Drone
from   aerobot_qr_search.mission_controller import MissionController
from   aerobot_qr_search.missions.debug_mission import DebugMission
from   aerobot_qr_search.missions.qr_mission import QRMission
from   aerobot_qr_search.visualizer import Visualizer


class AerobotQrSearch(Node):
    """ROS2 node for managing Aerobot QR search operations.

    Handles initialization of visualizer, drone, mission, and controller.
    Supports both standard QR mission and debug mode.

    Attributes:
        visualizer (Visualizer): Visualization handler for sensor data.
    """

    def __init__(self, drone_name: str = 'uav1', is_debugging: bool = False):
        """Initialize the AerobotQrSearch node.

        Sets up visualizer, drone, mission selection, and starts the mission controller.

        Args:
            drone_name (str, optional): Name of the drone. Defaults to 'uav1'.
            is_debugging (bool, optional): Enable debug mission mode.
                                           Defaults to False.
        """
        super().__init__('aerobot_qr_search')
        self.visualizer = Visualizer()
        self.visualizer.start()
        drone = Drone(
            drone_name=drone_name,
            node=self,
            visualizer=self.visualizer
        )
        mission = QRMission(drone=drone)
        if is_debugging:
            mission = DebugMission(drone=drone)
        controller = MissionController(drone=drone)
        Timer(2.0, controller.start_mission, [mission]).start()


def main(args=None):
    """Main entry point for running the Aerobot QR Search node.

    Initializes ROS2, spins the node, and handles shutdown.

    Args:
        args (list, optional): Command-line arguments. Defaults to None.
    """
    rclpy.init(args=args)
    navigator = AerobotQrSearch(is_debugging=False)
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
#!/usr/bin/env python3
import math
from shapely.geometry import LineString, Point

from aerobot_qr_search.drone import Drone
from aerobot_qr_search.missions.missions import Mission
from aerobot_qr_search.global_local import GlobalLocal


class DebugMission(Mission):
    HEIGHT = 5
    
    def __init__(self, drone: Drone):
        super().__init__(name="Debug Circle Mission", drone=drone)
        self.status = None

    def on_mission_start(self):
        self.drone.height = self.HEIGHT
        self.drone.safe_speed = True
        self.status = 'takeoff'

    def on_mission_end(self):
        pass

    def on_setpoint_callback(self):
        self.drone.update_navigation()
        match self.status:
            case 'takeoff':
                if self.drone.at_height:
                    point0 = Point(self.drone.info_sens.position.x, self.drone.info_sens.position.y)
                    point1 = self.get_relative_point(1.5, 2)
                    point2 = self.get_relative_point(5, 0)
                    avoid_path = LineString([point0, point1, point2])
                    self.drone.path = avoid_path
                    self.status = 'aboba'
            case 'aboba':
                pass
                # selfeee.logger.info('aboba')

    
    def get_relative_point(self, forward_m: float, side_m: float) -> Point:
        position = self.drone.info_sens.position
        yaw = math.radians(self.drone.info_sens.get_yaw())

        # Правильные формулы для смещения вперед и вбок
        x_global = position.x + forward_m * math.sin(yaw) + side_m * math.cos(yaw)
        y_global = position.y + forward_m * math.cos(yaw) - side_m * math.sin(yaw)

        return Point(x_global, y_global)

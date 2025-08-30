#!/usr/bin/env python3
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
        self.drone.abs_rotate_to(target_deg=200)
        self.status = 'takeoff'

    def on_mission_end(self):
        pass

    def on_setpoint_callback(self):
        self.drone.update_navigation()

        match self.status:
            case 'takeoff':
                self.logger.info(f'AT HEIGHT: {self.drone.at_height}')
                self.logger.info(f'STABLE: {self.drone.stable}')
                if self.drone.at_height and self.drone.stable:
                    self.logger.info("Takeoff complete, starting path")
                    self.status = 'rect_path'
                    cur_position = self.drone.info_sens.position
                    cur_point = Point(cur_position.x, cur_position.y)
                    self.drone.rotate_to(degree=-90)
                    path = Point(10, 10)
                    # path = LineString([
                    #     (cur_point.x, cur_point.y),
                    #     Point(cur_point.x + 6, cur_point.y),
                    #     Point(cur_point.x + 6, cur_point.y + 7), 
                    #     Point(cur_point.x, cur_point.y + 7),      
                    #     (cur_point.x, cur_point.y)              
                    # ])
                    self.drone.path = path
                else:
                    cur_height = self.drone.info_sens.position.z
                    self.logger.info(f"Height: ({cur_height:.2f}m/{self.HEIGHT}m)")
            case 'rect_path':
                self.logger.info(f'Progress: {self.drone.progress}')
#!/usr/bin/env python3
from shapely.geometry import LineString, Point

from aerobot_qr_search.drone import Drone
from aerobot_qr_search.missions.missions import Mission
from aerobot_qr_search.global_local import GlobalLocal


class DebugMission(Mission):
    HEIGHT = 5.25
    
    def __init__(self, drone: Drone):
        super().__init__(name="Debug Circle Mission", drone=drone)
        self.status = None
        self.point_idx = 0
        self.path = LineString(coordinates=[Point(0, 0), Point(-5, 0), Point(-5, -5), Point(0, -5), ])# [Point(0, 0), Point(-5, 0), Point(-5, -5), Point(0, -5)]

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
                self.logger.error(f'At height: {self.drone.at_height}. Current height (relative): {self.drone.info_sens.loc_z}. Monotonic: {self.drone.info_sens.position.z}')
                if self.drone.at_height:
                    self.logger.warning('At height!')
                    self.drone.path = self.path
                    self.status = 'rectangle'
            case 'rectangle':
                if self.drone.at_end:
                    self.logger.error('We are at the end of the path!')
                    # self.point_idx += 1
                    # if self.point_idx >= len(self.path):
                    #     self.point_idx = 0
                    # self.drone.path = self.path[self.point_idx]

        # self.logger.warning(str(self.status))

def land_cb(result):
    print(f'Land client is called') 
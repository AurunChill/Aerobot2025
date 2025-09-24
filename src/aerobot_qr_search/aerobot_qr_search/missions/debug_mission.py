#!/usr/bin/env python3
from shapely.geometry import LineString, Point

from aerobot_qr_search.drone import Drone
from aerobot_qr_search.missions.missions import Mission
from aerobot_qr_search.global_local import GlobalLocal


class DebugMission(Mission):
    HEIGHT = 2
    
    def __init__(self, drone: Drone):
        super().__init__(name="Debug Circle Mission", drone=drone)
        self.status = None

    def on_mission_start(self):
        self.drone.height = self.HEIGHT
        self.status = 'takeoff'

    def on_mission_end(self):
        pass

    def on_setpoint_callback(self):
        self.drone.update_navigation()
        match self.status:
            case 'takeoff':
                if self.drone.at_height:
                    self.drone.land_client.land(land_cb)
                    self.status = None

def land_cb(result):
    print(f'Land client is called')
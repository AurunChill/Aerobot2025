
from shapely.geometry import LineString, Point

from aerobot_qr_search.drone import Drone
from aerobot_qr_search.missions.missions import Mission
from aerobot_qr_search.global_local import GlobalLocal


class RaceMission(Mission):
    HEIGHT = 0.5
 
    def __init__(self, drone: Drone):
        super().__init__(name="Race mission", drone=drone)
        self.status = None

    def on_mission_start(self):
        self.drone.height = self.HEIGHT
        self.drone.safe_speed = True

    def on_mission_end(self):
        self.logger.info("||\n" * 10)

    def on_setpoint_callback(self):
        self.drone.update_navigation()

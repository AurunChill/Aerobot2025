from enum import Enum
from threading import Thread

from aerobot_qr_search.missions.missions import Mission
from aerobot_qr_search.drone import Drone
from aerobot_qr_search.waypoints import WayPoint
from aerobot_qr_search.mavros_lidar import Gap


class QRMissionStatus(Enum):
    STARTING = 0
    QR_SEARCHING = 1
    QR_FOUND = 2
    ROOM_SCAN = 3
    MOVE_TO_GAP = 4
    MOVE_THROUGH_GAP = 5
    PROCESSING = 6
    LAND = 7


class QRMission(Mission):
    """
    QR code mission
    """
    FLIGHT_Z = 1.75

    def __init__(self, drone: Drone):
        super().__init__(name="QR Code Mission", drone=drone)
        self.initial_yaw = None
        self.status: QRMissionStatus = QRMissionStatus.STARTING
        self.gaps: list[Gap] = []
        self.takeoff_point = WayPoint(x=0.0, y=0.0, z=self.FLIGHT_Z, relative_yaw_deg=0.0, hold_time_seconds=3.0)

    def on_mission_start(self):
        self.add_waypoints(waypoints=[self.takeoff_point, self.takeoff_point])
        
    def on_setpoint_callback(self):
        self.initial_yaw
    
    def on_waypoint_reached(self, waypoint_index):
        match self.status:
            case QRMissionStatus.STARTING:
                self._process_on_starting()
            case QRMissionStatus.QR_SEARCHING:
                self._process_on_qr_searching()
            case QRMissionStatus.QR_FOUND:
                self._process_on_qr_found()
            case QRMissionStatus.ROOM_SCAN:
                self._process_on_room_scan()
            case QRMissionStatus.MOVE_TO_GAP:
                self._process_on_move_to_gap()
            case QRMissionStatus.MOVE_THROUGH_GAP:
                self._process_on_move_through_gap()
            case QRMissionStatus.PROCESSING:
                pass
        if waypoint_index == self.get_waypoint_count() - 1:
            self.status = QRMissionStatus.ROOM_SCAN
        self.logger.info(f"Status: {self.status.name}")

    def _process_on_starting(self):
        self.initial_yaw = self.drone.imu_sensor.get_yaw_NED()
        self.logger.info(f"Initial yaw recorded: {self.initial_yaw:.1f}° (NED system)")
        self.status = QRMissionStatus.ROOM_SCAN
        self.add_waypoint(self.takeoff_point)

    def _process_on_room_scan(self):
        room_scan = self.drone.lidar.get_room_data(
            initial_yaw=self.initial_yaw, scan_height=self.FLIGHT_Z
        )
        if room_scan:
            distances, angles, gaps, poly, path, waypoints = room_scan
            thread = Thread(target=self.drone.lidar.visualize_once, args=(distances, angles, gaps, path, waypoints))
            thread.start()
            self.logger.info('Room Scan Finished\nGaps found: ' + str(len(gaps)))
            self.gaps = gaps
            global_waypoints = self.drone.convert_waypoints_to_global(waypoints=waypoints)
            self.logger.info('Drone position: ' + str(self.drone.loc_pos_sensor.get_position()))
            for waypoint in waypoints:
                self.logger.info("Local: Waypoint: " + str(waypoint))
                # self.add_waypoint(waypoint)
            for waypoint in global_waypoints:
                self.logger.info("Global: Waypoint: " + str(waypoint))
                # self.add_waypoint(waypoint)
            self.add_waypoint(self.takeoff_point)
            self.status = QRMissionStatus.LAND

    def _process_on_qr_searching(self):
        pass

    def _process_on_qr_found(self):
        pass

    def _process_on_move_to_gap(self):
        pass

    def _process_on_move_through_gap(self):
        pass

    def _process_on_land(self):
        self.status = QRMissionStatus.LAND        
        self.drone.land_client.land()

    def on_mission_complete(self):
        return super().on_mission_complete()
    
    def on_setpoint_callback(self):
        return super().on_setpoint_callback()
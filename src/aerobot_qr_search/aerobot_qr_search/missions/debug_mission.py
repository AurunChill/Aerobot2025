from threading import Thread

from aerobot_qr_search.mavros_lidar import Gap
from aerobot_qr_search.drone import Drone
from aerobot_qr_search.missions.missions import Mission
from aerobot_qr_search.waypoints import WayPoint, path_to_waypoints
from aerobot_qr_search.missions.global_local import GlobalLocal


class DebugMission(Mission):
    """
    Debug mission for testing - simple hover and camera test
    """
    
    def __init__(self, drone: Drone):
        super().__init__(name="Debug Test Mission", drone=drone)
    
    def on_mission_start(self):
        """Setup for debug mission"""
        if self.logger:
            self.logger.info("Debug mission started - testing cameras and basic flight")
        self.add_waypoint(WayPoint(0, 0, 2, 0, 2))
        
    def on_setpoint_callback(self):
        """Simple debug logging"""
        pass
    
    def on_waypoint_reached(self, waypoint_index: int):
        """Debug info for each waypoint"""
        print("INDEX IS ", waypoint_index)
        if waypoint_index == 0:
            scan_yaw = 9
            degree = scan_yaw - self.drone.imu_sensor.get_yaw_ENU() 
            room_scan = self.drone.lidar.get_room_data(b_angle=degree, b_step=0.8, scan_height=2, waypoint_spacing=1, distance_from_wall=1.25, hold_time_seconds=0)
            distances, angles, scaned_gaps, _, path, waypoints = room_scan
            start, end = waypoints[0], waypoints[-1]
            position = self.drone.loc_pos_sensor.get_position()
            if start.dist_to(position.x, position.y, position.z) > end.dist_to(position.x, position.y, position.z):
                waypoints = waypoints[::-1]
                path = path.reverse()
            Thread(
                target=self.drone.lidar.visualize_once,
                args=(distances, angles, scaned_gaps, path, waypoints)
            ).start()
            waypoints = GlobalLocal.convert_waypoints_to_global(waypoints, position_xy=(position.x, position.y), yaw_enu_deg=self.drone.imu_sensor.get_yaw_ENU())
            self.waypoints = waypoints
    
    def on_mission_complete(self):
        """Cleanup for debug mission"""
        if self.logger:
            self.logger.info("Debug mission completed")
            self.drone.land_client.land()


    def interpolate_waypoints(self, waypoints: list[WayPoint], interpolation_count: int = 2) -> list[WayPoint]:
            """Add intermediate waypoints between even pairs"""
            if len(waypoints) < 2:
                return waypoints
            
            interpolated = []
            
            for i in range(0, len(waypoints) - 1, 2):
                wp1 = waypoints[i]
                wp1.hold_time_seconds = 2.0
                interpolated.append(wp1)
                
                if i + 1 < len(waypoints):
                    wp2 = waypoints[i + 1]
                    wp2.hold_time_seconds = 2.0
                    
                    for j in range(1, interpolation_count + 1):
                        t = j / (interpolation_count + 1)
                        inter_wp = WayPoint(
                            x=wp1.x + (wp2.x - wp1.x) * t,
                            y=wp1.y + (wp2.y - wp1.y) * t,
                            z=wp1.z + (wp2.z - wp1.z) * t,
                            relative_yaw_deg=0.0,
                            hold_time_seconds=2.0
                        )
                        interpolated.append(inter_wp)
                    
                    interpolated.append(wp2)
            
            if len(waypoints) % 2 == 1:
                last_wp = waypoints[-1]
                last_wp.hold_time_seconds = 2.0
                interpolated.append(last_wp)
            
            return interpolated
from aerobot_qr_search.drone import Drone
from aerobot_qr_search.missions.missions import Mission
from aerobot_qr_search.waypoints import WayPoint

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
        self.waypoints = [
            WayPoint(x=0.0, y=0.0, z=2.0, relative_yaw_deg=0.0, hold_time_seconds=3.0),    # Takeoff
            WayPoint(x=2.0, y=0.0, z=2.0, relative_yaw_deg=90.0, hold_time_seconds=2.0),   # Move east, turn right
            WayPoint(x=2.0, y=2.0, z=2.0, relative_yaw_deg=90.0, hold_time_seconds=2.0),   # Move north
            WayPoint(x=0.0, y=2.0, z=2.0, relative_yaw_deg=90.0, hold_time_seconds=2.0),   # Move west
            WayPoint(x=0.0, y=0.0, z=2.0, relative_yaw_deg=90.0, hold_time_seconds=2.0),   # Move south
            WayPoint(x=0.0, y=0.0, z=0.1, relative_yaw_deg=0.0, hold_time_seconds=3.0),    # Land
        ]
        
    def on_setpoint_callback(self):
        """Simple debug logging"""
        pass
    
    def on_waypoint_reached(self, waypoint_index: int):
        """Debug info for each waypoint"""
        if self.logger:
            self.logger.info(f"Debug mission - reached waypoint {waypoint_index + 1}")
    
    def on_mission_complete(self):
        """Cleanup for debug mission"""
        if self.logger:
            self.logger.info("Debug mission completed")
            self.drone.land_client.land()

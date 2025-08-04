# missions.py
from abc import ABC, abstractmethod
from typing import Optional

from aerobot_qr_search.drone import Drone
from aerobot_qr_search.waypoints import WayPoint


class Mission(ABC):
    """
    Abstract base class for all missions
    Each mission type implements specific behavior while MissionController handles common logic
    """
    
    def __init__(self, name: str, drone: Drone):
        self.name = name
        self.drone = drone
        self.waypoints: list[WayPoint] = []
        self.logger = None  # Will be set by MissionController
    
    def add_waypoint(self, waypoint: WayPoint):
        """Add single waypoint to mission"""
        self.waypoints.append(waypoint)
        if self.logger:
            self.logger.info(f"Added waypoint: x={waypoint.x:.2f}, y={waypoint.y:.2f}, z={waypoint.z:.2f}")
    
    def add_waypoints(self, waypoints: list[WayPoint]):
        """Add multiple waypoints to mission"""
        self.waypoints.extend(waypoints)
        if self.logger:
            self.logger.info(f"Added {len(waypoints)} waypoints")
    
    def clear_waypoints(self):
        """Clear all waypoints"""
        self.waypoints.clear()
    
    def get_waypoint_count(self) -> int:
        """Get current number of waypoints"""
        return len(self.waypoints)
    
    @abstractmethod
    def on_mission_start(self):
        """Called when mission starts - setup mission-specific resources"""
        pass
    
    @abstractmethod
    def on_setpoint_callback(self):
        """Called every setpoint cycle (20Hz) - mission-specific updates"""
        pass
    
    @abstractmethod
    def on_waypoint_reached(self, waypoint_index: int):
        """Called when waypoint is reached - mission-specific actions"""
        pass
    
    @abstractmethod
    def on_mission_complete(self):
        """Called when mission completes - cleanup mission-specific resources"""
        pass
    

class DebugMission(Mission):
    """
    Debug mission for testing - simple hover and camera test
    """
    
    def __init__(self, drone: Drone):
        super().__init__(name="Debug Test Mission", drone=drone)
        self.dynamic_waypoints_added = False
    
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
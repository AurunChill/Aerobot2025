from abc import ABC, abstractmethod
from typing import Optional

from aerobot_qr_search.waypoints import WayPoint
from aerobot_qr_search.drone import Drone


class Mission(ABC):
    """
    Abstract base class for all missions
    Each mission type implements specific behavior while MissionController handles common logic
    """
    
    def __init__(self, name: str, drone: Drone):
        self.name = name
        self.drone = drone
        self.logger = None  # Will be set by MissionController
    
    @abstractmethod
    def generate_waypoints(self) -> list[tuple[float, float, float, float, float]]:
        """
        Generate waypoints for this mission
        Returns: list of (x, y, z, relative_yaw_deg, hold_time_seconds)
        """
        pass
    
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
    
    def can_add_dynamic_waypoints(self) -> bool:
        """Override if mission can add waypoints dynamically"""
        return False
    
    def get_next_waypoints(self) -> Optional[list[tuple[float, float, float, float, float]]]:
        """Override if mission needs to add waypoints dynamically"""
        return None


class DebugMission(Mission):
    """
    Debug mission for testing - simple hover and camera test
    """
    
    def __init__(self, drone: Drone):
        super().__init__(name="Debug Test Mission", drone=drone)
    
    def generate_waypoints(self) -> list[tuple[float, float, float, float, float]]:
        """Generate simple debug waypoints"""
        return [
            # (x, y, z, relative_yaw_deg, hold_time_seconds)
            (7.0, -1.0, 1.7, 0.0, 12.0),      # Takeoff
            (1.0, 0.0, 1.7, 0.0, 300.0),      # Climb to 10m - hold 3s
            # (2.0, 0.0, 10.0, 90.0, 5.0),     # Move east, turn right - hold 5s
            # (0.0, 2.0, 10.0, 180.0, 5.0),    # Move north, turn around - hold 5s
            # (-2.0, 0.0, 10.0, 270.0, 5.0),   # Move west, turn left - hold 5s
            # (0.0, 0.0, 10.0, 0.0, 3.0),      # Return center, face north - hold 3s
            # (0.0, 0.0, 0.0, 0.0, 0.0),      # Landing
        ]
    
    def on_mission_start(self):
        """Setup for debug mission"""
        if self.logger:
            self.logger.info("Debug mission started - testing cameras and basic flight")
        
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
            self.logger.info("Debug mission completed - cameras stopped")
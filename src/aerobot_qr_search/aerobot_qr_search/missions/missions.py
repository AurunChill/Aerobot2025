# missions.py
from abc import ABC, abstractmethod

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
    
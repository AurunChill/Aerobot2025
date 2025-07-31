from abc import ABC, abstractmethod
from typing import Optional

from aerobot_qr_search.map_controller import MapController


class Mission(ABC):
    """
    Abstract base class for all missions
    Each mission type implements specific behavior while MissionController handles common logic
    """
    
    def __init__(self, name: str):
        self.name = name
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


class BasicMission(Mission):
    """
    Basic takeoff-forward-return mission
    Simple waypoint-based flight with no special logic
    """
    
    def __init__(self):
        super().__init__("Basic Mission")
    
    def generate_waypoints(self) -> list[tuple[float, float, float, float, float]]:
        """Generate basic flight waypoints"""
        return [
            # (x, y, z, relative_yaw_deg, hold_time_seconds)
            (0.0, 0.0, 10.0, 0.0, 2.0),     # Climb to 10m - hold 2s
            (40.0, 0.0, 10.0, 0.0, 2.0),    # Forward 40m - hold 2s
            (40.0, 0.0, 10.0, 180.0, 3.0),  # Turn 180° - hold 3s for turn
            (0.0, 0.0, 10.0, 180.0, 2.0),   # Back to origin - hold 2s
            (0.0, 0.0, 10.0, 0.0, 3.0),     # Turn back to north - hold 3s
            (0.0, 0.0, 0.3, 0.0, 4.0),      # Near ground - hold 1s
            (0.0, 0.0, 0.0, 0.0, 7.0),      # Landing
        ]
    
    def on_mission_start(self):
        """Setup for basic mission"""
        if self.logger:
            self.logger.info("Basic mission started - simple waypoint following")
    
    def on_setpoint_callback(self):
        """No special logic needed for basic mission"""
        pass
    
    def on_waypoint_reached(self, waypoint_index: int):
        """No special actions for basic mission"""
        pass
    
    def on_mission_complete(self):
        """Cleanup for basic mission"""
        if self.logger:
            self.logger.info("Basic mission completed successfully")


class LidarMission(Mission):
    """
    LiDAR mapping and competition mission
    Uses MapController for room mapping and doorway detection
    """
    
    def __init__(self, map_controller: MapController):
        super().__init__("LiDAR Competition Mission")
        self.map_controller = map_controller
        self._viz_counter = 0
    
    def generate_waypoints(self) -> list[tuple[float, float, float, float, float]]:
        """Generate LiDAR mapping waypoints"""
        return self.map_controller.generate_complete_competition_mission()
    
    def on_mission_start(self):
        """Setup for LiDAR mission"""
        if self.logger:
            self.logger.info("LiDAR competition mission started")
        
        # Start MapController mission
        self.map_controller.start_mission()
        
        if self.logger:
            self.logger.info("LiDAR mapping and cameras activated")
    
    def on_setpoint_callback(self):
        """Update mapping and visualization every cycle"""
        # Update room map every cycle
        self.map_controller.update_room_map()
        
        # Visualize every 10 cycles (2Hz) for performance
        self._viz_counter += 1
        if self._viz_counter % 10 == 0:
            self.map_controller.visualize_competition_map()
    
    def on_waypoint_reached(self, waypoint_index: int):
        """Check for special waypoints in LiDAR mission"""
        if waypoint_index == 2:  # Special debug visualization
            self.map_controller.visualize_competition_map()
    
    def on_mission_complete(self):
        """Cleanup for LiDAR mission"""
        # Stop MapController mission
        self.map_controller.stop_mission()
        
        if self.logger:
            self.logger.info("LiDAR mission completed - cameras and mapping stopped")
    
    def can_add_dynamic_waypoints(self) -> bool:
        """LiDAR mission can add waypoints dynamically"""
        return True
    
    def get_next_waypoints(self) -> Optional[list[tuple[float, float, float, float, float]]]:
        """Get next phase of LiDAR mission (doorway approach, return home)"""
        return self.map_controller.get_next_mission_phase()


class DebugMission(Mission):
    """
    Debug mission for testing - simple hover and camera test
    """
    
    def __init__(self):
        super().__init__("Debug Test Mission")
    
    def generate_waypoints(self) -> list[tuple[float, float, float, float, float]]:
        """Generate simple debug waypoints"""
        return [
            # (x, y, z, relative_yaw_deg, hold_time_seconds)
            (0.0, 0.0, 10.0, 0.0, 3.0),      # Climb to 10m - hold 3s
            (2.0, 0.0, 10.0, 90.0, 5.0),     # Move east, turn right - hold 5s
            (0.0, 2.0, 10.0, 180.0, 5.0),    # Move north, turn around - hold 5s
            (-2.0, 0.0, 10.0, 270.0, 5.0),   # Move west, turn left - hold 5s
            (0.0, 0.0, 10.0, 0.0, 3.0),      # Return center, face north - hold 3s
            (0.0, 0.0, 0.0, 0.0, 0.0),      # Landing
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
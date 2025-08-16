#!/usr/bin/env python3

"""
Abstract base class for drone missions.

Provides common waypoint management and defines interface for mission-specific behavior.
"""

from abc import ABC, abstractmethod

from aerobot_qr_search.drone import Drone
from aerobot_qr_search.waypoints import WayPoint


class Mission(ABC):
    """Abstract base class for all drone missions.

    Defines the common interface and waypoint management for missions.
    Subclasses implement specific mission behaviors while the MissionController
    handles shared navigation logic.

    Attributes:
        name (str): Name of the mission.
        drone (Drone): Drone instance for hardware interaction.
        waypoints (list[WayPoint]): List of waypoints for the mission.
        waypoint_counter (int): Current waypoint being executed.
        logger (Logger): Logger instance (set by MissionController).
        is_finished (bool): Flag indicating if the mission is complete.
    """

    def __init__(self, name: str, drone: Drone):
        """Initialize the mission with name and drone reference.

        Args:
            name (str): Mission identifier.
            drone (Drone): Drone object for sensor and control access.
        """
        self.name = name
        self.drone = drone
        self.waypoints: list[WayPoint] = []
        self.waypoint_counter = 0
        self.logger = None
        self.is_finished = False
        self.navigation_reset_required = False

    def add_waypoint(self, waypoint: WayPoint):
        """Add a single waypoint to the mission.

        Args:
            waypoint (WayPoint): Waypoint to add.
        """
        self.waypoints.append(waypoint)
        if self.logger:
            self.logger.info(f"Added waypoint: x={waypoint.x:.2f}, y={waypoint.y:.2f}, z={waypoint.z:.2f}")

    def add_waypoints(self, waypoints: list[WayPoint]):
        """Add multiple waypoints to the mission.

        Args:
            waypoints (list[WayPoint]): List of waypoints to add.
        """
        self.waypoints.extend(waypoints)
        if self.logger:
            self.logger.info(f"Added {len(waypoints)} waypoints")

    def clear_waypoints(self):
        """Clear all waypoints and reset the counter."""
        old_count = len(self.waypoints)
        old_counter = self.waypoint_counter
        self.waypoints.clear()
        self.waypoint_counter = 0  
        self.navigation_reset_required = True
        
        if self.logger and (old_count > 0 or old_counter > 0):
            self.logger.info(f"Cleared {old_count} waypoints, reset counter from {old_counter} to 0")

    def reset_waypoint_counter(self):
        """Reset waypoint counter to 0."""
        old_counter = self.waypoint_counter
        self.waypoint_counter = 0
        if self.logger and old_counter > 0:
            self.logger.info(f"Reset waypoint counter from {old_counter} to 0")

    def advance_waypoint_counter(self):
        """Advance to the next waypoint."""
        self.waypoint_counter += 1
        if self.logger:
            self.logger.info(f"Advanced to waypoint {self.waypoint_counter + 1}")

    def get_current_waypoint(self) -> WayPoint:
        """Get the current waypoint if valid.
        
        If waypoint_counter exceeds available waypoints, returns the last waypoint
        to maintain position while mission adds new waypoints.
        
        Returns:
            WayPoint: Current waypoint, last waypoint if counter exceeds list, or None if no waypoints.
        """
        if not self.waypoints:
            return None
        
        # Если счетчик превышает количество waypoints, возвращаем последний
        if self.waypoint_counter >= len(self.waypoints):
            return self.waypoints[-1]  # ✅ Повторяем последний waypoint
        
        return self.waypoints[self.waypoint_counter]

    def get_waypoint_count(self) -> int:
        """Get the current number of waypoints.

        Returns:
            int: Number of waypoints in the mission.
        """
        return len(self.waypoints)

    @abstractmethod
    def on_mission_start(self):
        """Called when mission starts - setup mission-specific resources."""
        self.is_finished = False
        self.waypoint_counter = 0

    @abstractmethod
    def on_setpoint_callback(self):
        """Called every setpoint cycle (20Hz) - mission-specific updates."""
        pass

    @abstractmethod
    def on_waypoint_reached(self, waypoint_index: int):
        """Called when a waypoint is reached - mission-specific actions.

        Args:
            waypoint_index (int): Index of the reached waypoint.
        """
        pass

    @abstractmethod
    def on_mission_complete(self):
        """Called when mission completes - cleanup mission-specific resources."""
        self.is_finished = True
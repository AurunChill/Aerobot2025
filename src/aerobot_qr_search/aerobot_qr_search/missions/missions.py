#!/usr/bin/env python3

"""
Abstract base class for drone missions.

Provides interface for mission-specific behavior without waypoint management.
"""

from   abc import ABC, abstractmethod
import time
from   threading import Thread

from   aerobot_qr_search.drone import Drone


class Mission(ABC):
    """Abstract base class for all drone missions.

    Defines the interface for mission implementation with high-frequency
    control loop through on_setpoint_callback.

    Attributes:
        name (str): Name of the mission.
        drone (Drone): Drone instance for hardware interaction.
        logger (Logger): Logger instance for status reporting.
        is_running (bool): Flag indicating if the mission is active.
        start_time (float): Timestamp when mission started.
    """

    def __init__(self, name: str, drone: Drone):
        """Initialize the mission with name and drone reference.

        Args:
            name (str): Mission identifier.
            drone (Drone): Drone object for sensor and control access.
        """
        self.name = name
        self.drone = drone
        self.logger = drone.logger
        self.is_running = False
        self.start_time = None
        self.mission_thread = None
        self.setpoint_timer = None

    def start(self):
        """Start the mission execution."""
        if self.is_running:
            self.logger.warning(f"Mission {self.name} is already running")
            return
        
        self.logger.info(f"Starting mission: {self.name}")
        self.is_running = True
        self.start_time = time.time()
        
        # Start mission in separate thread
        self.mission_thread = Thread(target=self._run_mission, daemon=True)
        self.mission_thread.start()
    
    def stop(self):
        """Stop the mission execution."""
        if not self.is_running:
            return
        
        self.logger.info(f"Stopping mission: {self.name}")
        self.is_running = False
        
        # Stop drone movement
        self.drone.stop_movement()
        
        # Call mission cleanup
        self.on_mission_end()
    
    def _run_mission(self):
        """Main mission execution loop."""
        try:
            # Initialize OFFBOARD mode
            self._initialize_offboard()
            
            # Call mission start callback
            self.on_mission_start()
            
            # Start high-frequency setpoint loop
            self._start_setpoint_loop()
            
            # Keep mission running
            while self.is_running:
                time.sleep(0.1)
                
        except Exception as e:
            self.logger.error(f"Mission error: {e}")
            self.stop()
    
    def _initialize_offboard(self):
        """Initialize OFFBOARD mode and arm the drone."""
        self.logger.info("Initializing OFFBOARD mode...")
        
        # Send initial setpoints to establish stream
        for _ in range(10):
            self.drone.position_sp.publish_setpoint(0, 0, 2, 0)
            time.sleep(0.1)
        
        # Set OFFBOARD mode
        if not self.drone.set_mode_client.set_offboard_mode():
            raise RuntimeError("Failed to set OFFBOARD mode")
        
        # Arm the drone
        if not self.drone.arming_client.arm():
            raise RuntimeError("Failed to arm drone")
        
        self.logger.info("OFFBOARD mode active and drone armed")
    
    def _start_setpoint_loop(self):
        """Start the high-frequency setpoint publishing loop."""
        def setpoint_callback():
            while self.is_running:
                # Update drone navigation state
                self.drone.update_navigation()
                
                # Call mission-specific callback
                self.on_setpoint_callback()
                
                # 20Hz update rate
                time.sleep(0.05)
        
        # Start setpoint thread
        setpoint_thread = Thread(target=setpoint_callback, daemon=True)
        setpoint_thread.start()
    
    def get_elapsed_time(self) -> float:
        """Get elapsed time since mission start.
        
        Returns:
            float: Elapsed time in seconds.
        """
        if self.start_time is None:
            return 0.0
        return time.time() - self.start_time

    @abstractmethod
    def on_mission_start(self):
        """Called when mission starts - setup mission-specific resources."""
        pass

    @abstractmethod
    def on_setpoint_callback(self):
        """Called every setpoint cycle (20Hz) - mission-specific updates."""
        pass

    @abstractmethod
    def on_mission_end(self):
        """Called when mission ends - cleanup mission-specific resources."""
        pass
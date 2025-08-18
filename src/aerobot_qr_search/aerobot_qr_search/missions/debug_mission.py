#!/usr/bin/env python3

"""
Debug mission for testing line-based navigation.

Simple mission where drone takes off and flies in a circle.
"""

import math
import time
from shapely.geometry import LineString, Point

from aerobot_qr_search.drone import Drone
from aerobot_qr_search.missions.missions import Mission


class DebugMission(Mission):
    """Debug mission for testing line-based navigation with circular flight."""
    
    def __init__(self, drone: Drone):
        """Initialize debug mission.
        
        Args:
            drone (Drone): Drone instance for control.
        """
        super().__init__(name="Debug Circle Mission", drone=drone)
        
        # Mission parameters
        self.takeoff_height = 5.0  # meters
        self.circle_radius = 10.0  # meters
        self.circle_segments = 36  # number of segments for circle approximation
        self.flight_speed = 100  # percentage of max speed
        
        # Mission state
        self.phase = "takeoff"  # takeoff, circle, rotate_demo, landing
        self.phase_start_time = None
        self.circle_path = None
        self.rotation_count = 0
        
        
    def on_mission_start(self):
        """Setup for debug mission."""
        self.logger.info("Debug circle mission started")
        self.logger.info(f"Takeoff height: {self.takeoff_height}m")
        self.logger.info(f"Circle radius: {self.circle_radius}m")
        
        # Start with takeoff phase
        self.phase = "takeoff"
        self.phase_start_time = time.time()
        
        # Build circular path for later use
        self._build_circle_path()
        
        # Clear flight history for fresh start
        self.drone.clear_flight_history()
        
        
    def on_setpoint_callback(self):
        """Mission logic executed at 20Hz."""
        if self.phase == "takeoff":
            self._handle_takeoff_phase()
            
        elif self.phase == "circle":
            self._handle_circle_phase()
            
        elif self.phase == "rotate_demo":
            self._handle_rotation_demo()
            
        elif self.phase == "landing":
            self._handle_landing_phase()
            
    def on_mission_end(self):
        """Cleanup for debug mission."""
        self.logger.info("Debug circle mission completed")
        self.logger.info(f"Total mission time: {self.get_elapsed_time():.1f}s")
        
        # Ensure drone lands
        self.drone.land_client.land()
        time.sleep(5)
        self.drone.arming_client.disarm()
        
    def _build_circle_path(self):
        """Build a circular path around the takeoff position."""
        # Get current position as center
        current_pos = self.drone.loc_pos_sensor.get_position()
        center_x = current_pos.x
        center_y = current_pos.y
        
        # Generate circle points
        points = []
        for i in range(self.circle_segments + 1):  # +1 to close the circle
            angle = (2 * math.pi * i) / self.circle_segments
            x = center_x + self.circle_radius * math.cos(angle)
            y = center_y + self.circle_radius * math.sin(angle)
            points.append((x, y))
        
        self.circle_path = LineString(points)
        self.logger.info(f"Circle path created with {len(points)} points")
        
        
    def _handle_takeoff_phase(self):
        """Handle takeoff to target height."""
        current_pos = self.drone.loc_pos_sensor.get_position()
        phase_time = time.time() - self.phase_start_time
        
        # Check if reached target height
        if current_pos.z >= self.takeoff_height:
            self.logger.info(f"Takeoff complete at {current_pos.z:.1f}m")
            self.phase = "circle"
            self.phase_start_time = time.time()
            
            # Start circle flight
            self.drone.move_along(self.circle_path, self.takeoff_height, self.flight_speed)

        else:
            # Continue ascending
            if phase_time < 1.0:
                # Initial position hold for stability
                self.drone.position_sp.publish_setpoint(0, 0, 2, 0)
            else:
                # Ascend to target height
                self.drone.velocity_sp.publish_setpoint(0, 0, 10.0, 0)
                
    def _handle_circle_phase(self):
        """Handle circular flight pattern."""
        phase_time = time.time() - self.phase_start_time
        
        # Fly in circle for 30 seconds
        if phase_time > 180.0:
            self.logger.info("Circle flight complete, starting rotation demo")
            self.phase = "rotate_demo"
            self.phase_start_time = time.time()
            self.rotation_count = 0
            
            # Stop circle movement
            self.drone.stop_movement()
            
        else:
            # Demonstrate rotation while flying - only if previous rotation is complete
            if int(phase_time) == 10 and self.drone.is_rotation_complete():
                self.logger.info("Adding 90° rotation while flying")
                self.drone.rotate_to(90)
            elif int(phase_time) == 15 and self.drone.is_rotation_complete():
                self.logger.info("Previous rotation complete, now rotating to face north (0° ENU)")
                self.drone.abs_rotate_to(0, 'enu')
            elif int(phase_time) == 20 and self.drone.is_rotation_complete():
                # Example of waiting for rotation before doing something
                self.logger.info("Rotation complete! Continuing circle flight...")
                
            # Log status periodically
            if int(phase_time) % 5 == 0 and int(phase_time) > 0:
                rotation_status = "complete" if self.drone.is_rotation_complete() else "in progress"
                progress = self.drone.get_path_progress_percent()
                at_end = self.drone.is_at_path_end()
                current_yaw = self.drone.imu_sensor.get_yaw_ENU() if hasattr(self.drone, 'imu_sensor') else 0
                self.logger.info(f"Status - Progress: {progress:.1f}%, At end: {at_end}, Yaw: {current_yaw:.0f}°, Rotation: {rotation_status}")
                    
    def _handle_rotation_demo(self):
        """Demonstrate rotation capabilities."""
        phase_time = time.time() - self.phase_start_time
        
        # Perform 4 rotations, waiting for each to complete
        if self.rotation_count == 0 and self.drone.is_rotation_complete():
            self.logger.info("Rotating 90° right")
            self.drone.rotate_to(90)
            self.rotation_count = 1
            
        elif self.rotation_count == 1 and phase_time > 3 and self.drone.is_rotation_complete():
            self.logger.info("Rotation 1 complete. Rotating 180° (face opposite)")
            self.drone.rotate_to(180)
            self.rotation_count = 2
            
        elif self.rotation_count == 2 and phase_time > 6 and self.drone.is_rotation_complete():
            self.logger.info("Rotation 2 complete. Rotating to face east (90° ENU)")
            self.drone.abs_rotate_to(90, 'enu')
            self.rotation_count = 3
            
        elif self.rotation_count == 3 and phase_time > 9 and self.drone.is_rotation_complete():
            self.logger.info("Rotation 3 complete. Rotating back to north (0° ENU)")
            self.drone.abs_rotate_to(0, 'enu')
            self.rotation_count = 4
            
        elif self.rotation_count == 4 and self.drone.is_rotation_complete():
            self.logger.info("All rotations complete!")
            self.rotation_count = 5
                
        # After 15 seconds or all rotations done, move to landing
        if phase_time > 15.0 or (self.rotation_count == 5 and self.drone.is_rotation_complete()):
            self.logger.info("Rotation demo complete, landing")
            self.phase = "landing"
            self.phase_start_time = time.time()
            
    def _handle_landing_phase(self):
        """Handle landing sequence."""
        self.drone.land_client.land()
        self.stop()
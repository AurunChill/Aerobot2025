import time
import threading
import math
from enum import Enum

from aerobot_qr_search.drone import Drone


class MissionType(Enum):
    """Available mission types"""
    TAKEOFF_FORWARD_RETURN = "takeoff_forward_return"


class MissionStatus(Enum):
    """Mission status states"""
    INACTIVE = "inactive"
    STARTING = "starting"
    ACTIVE = "active"
    COMPLETED = "completed"
    FAILED = "failed"
    EMERGENCY_STOP = "emergency_stop"


class MissionController:
    """
    Handles OFFBOARD missions using existing Drone architecture
    Uses drone.position_sp, drone.velocity_sp, drone.arming_client etc.
    """
    
    def __init__(self, drone: Drone):
        """
        Initialize MissionController using existing Drone object
        drone: Drone object with all sensors, services, and setpoints already initialized
        """
        self.drone = drone
        self.node = drone.node
        
        # Mission state
        self.status = MissionStatus.INACTIVE
        self.current_mission_type = None
        self.mission_waypoints = []
        self.current_waypoint = 0
        self.mission_start_time = None
        self.mission_thread = None
        
        # Create timer for OFFBOARD setpoint publishing (20Hz = 50ms) 
        # This is MANDATORY for OFFBOARD mode
        self.setpoint_timer = self.node.create_timer(0.05, self._setpoint_callback)
        self.node.get_logger().info("MissionController initialized")
    
    def start_mission(self, mission_type: MissionType = MissionType.TAKEOFF_FORWARD_RETURN):
        """
        Start specified mission type
        This is the ONLY method you need to call!
        """
        if self.status == MissionStatus.ACTIVE:
            self.node.get_logger().warning("Mission already active! Stop current mission first.")
            return False
        
        self.node.get_logger().info(f"Starting mission: {mission_type.value}")
        self.current_mission_type = mission_type
        self.status = MissionStatus.STARTING
        
        # Load waypoints for selected mission
        self._load_mission_waypoints(mission_type)
        
        # Start mission in separate thread
        self.mission_thread = threading.Thread(target=self._execute_mission_sequence, daemon=True)
        self.mission_thread.start()
        
        return True
    
    def stop_mission(self):
        """Stop current mission and hover"""
        self.node.get_logger().info("Stopping mission...")
        self.status = MissionStatus.INACTIVE
        self.drone.velocity_sp.hover()  # Use drone's velocity setpoint
    
    def emergency_stop(self):
        """Emergency stop - immediate hover"""
        self.node.get_logger().warning("EMERGENCY STOP!")
        self.status = MissionStatus.EMERGENCY_STOP
        self.drone.velocity_sp.emergency_stop()  # Use drone's emergency stop
    
    def get_status(self) -> str:
        """Get current mission status as string"""
        if self.status == MissionStatus.INACTIVE:
            return "Mission inactive"
        elif self.status == MissionStatus.STARTING:
            return "Mission starting..."
        elif self.status == MissionStatus.ACTIVE:
            if self.mission_start_time:
                elapsed = time.time() - self.mission_start_time
                total_waypoints = len(self.mission_waypoints)
                progress_pct = int((self.current_waypoint / total_waypoints) * 100) if total_waypoints > 0 else 0
                return (f"Mission: {self.current_mission_type.value} | "
                       f"Progress: {progress_pct}% ({self.current_waypoint}/{total_waypoints}) | "
                       f"Time: {elapsed:.1f}s")
            return "Mission active"
        else:
            return f"Mission {self.status.value}"
    
    def _setpoint_callback(self):
        """
        Called at 20Hz - REQUIRED for OFFBOARD mode
        Automatically publishes setpoints to prevent failsafe
        """
        if self.status == MissionStatus.ACTIVE:
            self._execute_current_waypoint()
        elif self.status == MissionStatus.STARTING:
            # During startup, hover at takeoff position
            self.drone.position_sp.publish_setpoint(0.0, 0.0, 2.0, 0.0)
        else:
            # Default: hover at safe altitude to prevent failsafe
            self.drone.position_sp.publish_setpoint(0.0, 0.0, 2.0, 0.0)
    
    def _load_mission_waypoints(self, mission_type: MissionType):
        """Load waypoints for specified mission type"""
        if mission_type == MissionType.TAKEOFF_FORWARD_RETURN:
            # Original mission: takeoff → forward 40m → turn 180° → back 40m → turn 180° → land
            self.mission_waypoints = [
                # (x, y, z, yaw_deg, duration_seconds)
                (0.0, 0.0, 2.0, 0.0, 20.0),   # Initial hover
                (0.0, 0.0, 10.0, 0.0, 20.0),  # Climb to 10m
                (10.0, 0.0, 10.0, 0.0, 20.0), # Forward 10m
                (20.0, 0.0, 10.0, 0.0, 20.0), # Forward 20m
                (30.0, 0.0, 10.0, 0.0, 20.0), # Forward 30m
                (40.0, 0.0, 10.0, 0.0, 20.0), # Forward 40m
                (40.0, 0.0, 10.0, 90.0, 20.0), # Turn 90°
                (40.0, 0.0, 10.0, 180.0, 20.0), # Turn 180°
                (30.0, 0.0, 10.0, 180.0, 20.0), # Back 10m
                (20.0, 0.0, 10.0, 180.0, 20.0), # Back 20m
                (10.0, 0.0, 10.0, 180.0, 20.0), # Back 30m
                (0.0, 0.0, 10.0, 180.0, 20.0),  # Back to origin
                (0.0, 0.0, 10.0, 90.0, 20.0),  # Turn 90°
                (0.0, 0.0, 10.0, 0.0, 20.0),   # Turn to 0°
                (0.0, 0.0, 5.0, 0.0, 20.0),    # Descend to 5m
                (0.0, 0.0, 2.0, 0.0, 20.0),    # Descend to 2m
                (0.0, 0.0, 0.5, 0.0, 20.0),    # Slow descent
                (0.0, 0.0, 0.0, 0.0, 20.0),    # Landing
            ]
        self.node.get_logger().info(f"Loaded {len(self.mission_waypoints)} waypoints for {mission_type.value}")
    
    def _execute_mission_sequence(self):
        """Execute the complete OFFBOARD mission sequence using Drone services"""
        try:
            # Step 1: Start setpoint stream
            self.node.get_logger().info("Starting setpoint stream...")
            self.current_waypoint = 0
            self.mission_start_time = time.time()
            
            # Give time for setpoint stream to stabilize
            time.sleep(2)
            
            # Step 2: Set OFFBOARD mode using drone's service
            self.node.get_logger().info("Setting OFFBOARD mode...")
            success = self.drone.set_mode_client.set_offboard_mode()
            if not success:
                self.node.get_logger().error("Failed to set OFFBOARD mode!")
                self.status = MissionStatus.FAILED
                return
            
            time.sleep(1)
            
            # Step 3: Arm drone using drone's service
            self.node.get_logger().info("Arming drone...")
            success = self.drone.arming_client.arm()
            if not success:
                self.node.get_logger().error("Failed to arm drone!")
                self.status = MissionStatus.FAILED
                return
            
            # Step 4: Mission is now active
            self.status = MissionStatus.ACTIVE
            self.node.get_logger().info(f"Mission {self.current_mission_type.value} started successfully!")
            
            # Step 5: Monitor mission progress
            total_duration = sum(wp[4] for wp in self.mission_waypoints)
            start_time = time.time()
            
            while (self.status == MissionStatus.ACTIVE and 
                   self.current_waypoint < len(self.mission_waypoints)):
                
                elapsed = time.time() - start_time
                if elapsed > total_duration + 10:  # Safety timeout
                    self.node.get_logger().warning("Mission timeout reached!")
                    break
                
                # Log progress every 10 seconds
                if int(elapsed) % 10 == 0:
                    self.node.get_logger().info(self.get_status())
                
                time.sleep(1)
            
            # Step 6: Mission completed
            if self.status == MissionStatus.ACTIVE:
                self.status = MissionStatus.COMPLETED
                self.node.get_logger().info("Mission completed successfully!")
            
            # Step 7: Disarm drone using drone's service
            time.sleep(3)
            self.drone.arming_client.disarm()
            self.node.get_logger().info("Drone disarmed")
            
        except Exception as e:
            self.node.get_logger().error(f"Mission failed with exception: {e}")
            self.status = MissionStatus.FAILED
            self.emergency_stop()
    
    def _execute_current_waypoint(self):
        """Execute current waypoint based on mission timeline"""
        if not self.mission_waypoints or self.current_waypoint >= len(self.mission_waypoints):
            return
            
        # Calculate elapsed time since mission start
        elapsed_time = time.time() - self.mission_start_time
        
        # Calculate cumulative time for current waypoint
        cumulative_time = 0
        for i in range(self.current_waypoint + 1):
            cumulative_time += self.mission_waypoints[i][4]
        
        # Check if it's time to move to next waypoint
        if elapsed_time >= cumulative_time and self.current_waypoint < len(self.mission_waypoints) - 1:
            self.current_waypoint += 1
            x, y, z, yaw, duration = self.mission_waypoints[self.current_waypoint]
            self.node.get_logger().info(f"→ Waypoint {self.current_waypoint}: "
                                      f"({x:.1f}, {y:.1f}, {z:.1f}m, {yaw:.0f}°)")
        
        # Publish current waypoint setpoint using drone's position setpoint
        if self.current_waypoint < len(self.mission_waypoints):
            x, y, z, yaw, duration = self.mission_waypoints[self.current_waypoint]
            yaw_rad = math.radians(yaw)
            self.drone.position_sp.publish_setpoint(x, y, z, yaw_rad)
    
    def get_sensor_data(self):
        """Get current sensor data from drone - useful for debugging"""
        data = {}
        try:
            if self.drone.imu_sensor.data:
                data['yaw'] = self.drone.imu_sensor.get_yaw()
            if self.drone.gps_sensor.data:
                data['gps'] = {
                    'lat': self.drone.gps_sensor.get_latitude(),
                    'lon': self.drone.gps_sensor.get_longitude(),
                    'alt': self.drone.gps_sensor.get_altitude()
                }
            if self.drone.barometer.data:
                data['altitude'] = self.drone.barometer.get_relative_altitude()
        except:
            pass
        return data
    
    def enable_sensor_visualization(self):
        """Enable real-time sensor visualization during mission"""
        # Uncomment visualizations in sensor callbacks
        if hasattr(self.drone.lidar, 'visualize'):
            # Enable lidar visualization
            original_callback = self.drone.lidar.subscribe_callback
            def new_callback(data):
                original_callback(data)
                if self.status == MissionStatus.ACTIVE:
                    self.drone.lidar.visualize()
            self.drone.lidar.subscribe_callback = new_callback
        
        if hasattr(self.drone.camera, 'visualize'):
            # Enable camera visualization
            original_callback = self.drone.camera.subscribe_callback
            def new_callback(data):
                original_callback(data)
                if self.status == MissionStatus.ACTIVE:
                    self.drone.camera.visualize()
            self.drone.camera.subscribe_callback = new_callback
